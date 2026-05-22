#!/usr/bin/env python3
"""Collect InterviewSim-style YouTube transcript dataset for a public figure.

Outputs a temporal video-level split:
  datasets/<slug>/raw_transcripts/
  datasets/<slug>/all_videos.jsonl
  datasets/<slug>/train.jsonl
  datasets/<slug>/test.jsonl
  datasets/<slug>/train_corpus.txt
  datasets/<slug>/test_corpus.txt
  datasets/<slug>/metadata.json
  datasets/<slug>/README.md
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import time
import tempfile
from datetime import datetime
from pathlib import Path

from youtube_transcript_api import YouTubeTranscriptApi
from youtube_transcript_api._errors import NoTranscriptFound


def slugify(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")


def clean_name(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", text).strip("_")[:80] or "video"


def search_videos(target: str, max_total: int) -> list[dict]:
    queries = [
        f"{target} interview",
        f"{target} podcast",
        f"{target} conversation",
        f"{target} talk keynote",
    ]
    videos = []
    seen = set()
    per_query = max(8, max_total // len(queries) + 4)
    for q in queries:
        if len(videos) >= max_total:
            break
        print(f"[search] {q}", flush=True)
        cmd = ["yt-dlp", "--dump-json", "--skip-download", "--flat-playlist", f"ytsearch{per_query}:{q}"]
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=90)
        if result.returncode != 0:
            print(f"[warn] yt-dlp search failed: {result.stderr[:300]}", flush=True)
            continue
        for line in result.stdout.splitlines():
            if not line.strip():
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError:
                continue
            vid = item.get("id")
            if not vid or vid in seen:
                continue
            duration = item.get("duration") or 0
            if duration and duration < 300:
                continue
            title = item.get("title") or ""
            seen.add(vid)
            videos.append({
                "id": vid,
                "url": f"https://www.youtube.com/watch?v={vid}",
                "title": title,
                "channel": item.get("channel") or item.get("uploader") or "",
                "duration": duration,
                "view_count": item.get("view_count"),
                "upload_date": item.get("upload_date") or item.get("release_date"),
                "query": q,
            })
            if len(videos) >= max_total:
                break
    return videos


def enrich_metadata(video: dict) -> dict:
    cmd = ["yt-dlp", "--dump-json", "--skip-download", video["url"]]
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=90)
    if result.returncode == 0 and result.stdout.strip():
        try:
            meta = json.loads(result.stdout.splitlines()[0])
            for key in ["upload_date", "timestamp", "release_date", "duration", "view_count", "channel", "uploader", "webpage_url"]:
                if meta.get(key) is not None:
                    video[key] = meta.get(key)
        except Exception as exc:
            video["metadata_error"] = repr(exc)
    else:
        video["metadata_error"] = result.stderr[:500]
    video["upload_year"] = (video.get("upload_date") or "")[:4]
    return video


def parse_vtt(vtt: str) -> str:
    texts = []
    seen = set()
    for line in vtt.splitlines():
        line = line.strip()
        if not line or "-->" in line or line.startswith("WEBVTT") or line.startswith("Kind:") or line.startswith("Language:") or line.isdigit():
            continue
        line = re.sub(r"<[^>]+>", "", line)
        line = re.sub(r"&[a-z]+;", " ", line)
        line = re.sub(r"\s+", " ", line).strip()
        if line and line not in seen:
            seen.add(line)
            texts.append(line)
    return " ".join(texts)


def fetch_transcript_with_ytdlp(video_id: str) -> tuple[list[dict], str]:
    with tempfile.TemporaryDirectory() as td:
        outtmpl = str(Path(td) / "%(id)s")
        cmd = [
            "yt-dlp", "--write-auto-sub", "--write-sub", "--skip-download",
            "--sub-lang", "en,en-US,en-GB,zh-Hans,zh-TW,zh",
            "--sub-format", "vtt", "-o", outtmpl,
            f"https://www.youtube.com/watch?v={video_id}",
        ]
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
        vtts = list(Path(td).glob("*.vtt"))
        if not vtts:
            raise RuntimeError(f"yt-dlp subtitles failed: {result.stderr[:300]}")
        text = parse_vtt(vtts[0].read_text(encoding="utf-8", errors="replace"))
        return [], text


def fetch_transcript(video_id: str) -> tuple[list[dict], str]:
    api = YouTubeTranscriptApi()
    fetched = None
    try:
        for langs in (["en"], ["en-US", "en-GB"], ["zh-Hans", "zh-TW", "zh"]):
            try:
                fetched = api.fetch(video_id, languages=langs)
                break
            except NoTranscriptFound:
                continue
        if fetched is not None:
            segments = [dict(start=float(t.start), duration=float(t.duration), text=t.text) for t in fetched]
            text = " ".join(seg["text"].replace("\n", " ").strip() for seg in segments if seg["text"].strip())
            return segments, text
    except Exception as exc:
        print(f"  transcript-api failed, trying yt-dlp subtitles: {type(exc).__name__}", flush=True)
    return fetch_transcript_with_ytdlp(video_id)


def write_corpus(base: Path, split: str, rows: list[dict]) -> None:
    parts = []
    for row in rows:
        text = Path(row["text_file"]).read_text(encoding="utf-8")
        parts.append(f"# {row['title']}\nUpload date: {row.get('upload_date')}\nURL: {row['url']}\nChannel: {row.get('channel','')}\n\n{text}")
    (base / f"{split}_corpus.txt").write_text("\n\n---\n\n".join(parts), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--target", required=True)
    parser.add_argument("--slug", default=None)
    parser.add_argument("--output-root", type=Path, default=Path("datasets"))
    parser.add_argument("--max-videos", type=int, default=12)
    parser.add_argument("--min-chars", type=int, default=1000)
    parser.add_argument("--train-ratio", type=float, default=0.8)
    args = parser.parse_args()

    slug = args.slug or slugify(args.target)
    base = args.output_root / slug
    raw = base / "raw_transcripts"
    raw.mkdir(parents=True, exist_ok=True)

    print(f"[collect] target={args.target} slug={slug}", flush=True)
    candidates = search_videos(args.target, args.max_videos)
    print(f"[collect] candidates={len(candidates)}", flush=True)

    records = []
    errors = []
    for idx, video in enumerate(candidates, 1):
        print(f"[video] {idx}/{len(candidates)} {video['id']} {video['title'][:80]}", flush=True)
        video = enrich_metadata(video)
        try:
            segments, text = fetch_transcript(video["id"])
            if len(text) < args.min_chars:
                raise RuntimeError(f"transcript too short: {len(text)} chars")
            rec = dict(video)
            rec.update({
                "target": args.target,
                "transcript_chars": len(text),
                "segment_count": len(segments),
                "raw_file": str(raw / f"{idx:02d}_{video['id']}_{clean_name(video['title'])}.json"),
                "text_file": str(raw / f"{idx:02d}_{video['id']}_{clean_name(video['title'])}.txt"),
            })
            Path(rec["raw_file"]).write_text(json.dumps({"metadata": rec, "segments": segments}, ensure_ascii=False, indent=2), encoding="utf-8")
            Path(rec["text_file"]).write_text(text, encoding="utf-8")
            records.append(rec)
            print(f"  ok date={rec.get('upload_date')} chars={len(text)}", flush=True)
        except Exception as exc:
            errors.append({"video": video, "error": repr(exc)})
            print(f"  skip {type(exc).__name__}: {exc}", flush=True)
        time.sleep(0.25)

    records = sorted(records, key=lambda r: (r.get("upload_date") or "00000000", r.get("title", ""), r.get("id", "")))
    cut = int(len(records) * args.train_ratio)
    if len(records) > 1:
        cut = max(1, min(cut, len(records) - 1))
    train, test = records[:cut], records[cut:]

    for name, rows in [("all_videos.jsonl", records), ("train.jsonl", train), ("test.jsonl", test)]:
        (base / name).write_text("\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + ("\n" if rows else ""), encoding="utf-8")
    write_corpus(base, "train", train)
    write_corpus(base, "test", test)
    (base / "errors.json").write_text(json.dumps(errors, ensure_ascii=False, indent=2), encoding="utf-8")

    meta = {
        "target": args.target,
        "slug": slug,
        "created_at": datetime.now().isoformat(),
        "unit": "youtube_video_transcript",
        "split_policy": "Sort by upload_date; oldest 80% videos as train, newest 20% videos as test",
        "candidate_video_count": len(candidates),
        "collected_transcript_count": len(records),
        "train_count": len(train),
        "test_count": len(test),
        "train_chars": sum(r.get("transcript_chars", 0) for r in train),
        "test_chars": sum(r.get("transcript_chars", 0) for r in test),
    }
    (base / "metadata.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    readme = f"""# {args.target} InterviewSim-style YouTube Dataset\n\n- Target: {args.target}\n- Transcripts: {len(records)}\n- Train videos: {len(train)}\n- Test videos: {len(test)}\n- Train chars: {meta['train_chars']:,}\n- Test chars: {meta['test_chars']:,}\n\nSplit: oldest 80% by `upload_date` for train, newest 20% for test.\n"""
    (base / "README.md").write_text(readme, encoding="utf-8")
    print(json.dumps(meta, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
