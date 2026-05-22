#!/usr/bin/env python3
"""Collect InterviewSim-style web/PDF transcript datasets.

Input is a JSON file with records:
[
  {"date":"20250101", "title":"...", "url":"https://...", "type":"html"},
  {"date":"20250201", "title":"...", "url":"https://...", "type":"pdf"}
]
"""
import argparse
import json
import re
from datetime import datetime
from pathlib import Path

import fitz
import requests
from bs4 import BeautifulSoup


def html_text(url: str) -> str:
    resp = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=35)
    resp.raise_for_status()
    soup = BeautifulSoup(resp.text, "html.parser")
    for tag in soup(["script", "style", "nav", "footer", "header", "aside", "form"]):
        tag.decompose()
    node = soup.find("article") or soup.find("main") or soup.body or soup
    return re.sub(r"\n{3,}", "\n\n", node.get_text("\n", strip=True))


def pdf_text(url: str) -> str:
    resp = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=50)
    resp.raise_for_status()
    doc = fitz.open(stream=resp.content, filetype="pdf")
    return "\n\n".join(page.get_text() for page in doc)


def safe_name(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", text)[:80]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + ("\n" if rows else ""), encoding="utf-8")


def corpus(rows: list[dict]) -> str:
    parts = []
    for r in rows:
        text = Path(r["text_file"]).read_text(encoding="utf-8")
        parts.append(f"# {r['title']}\nDate: {r['date']}\nURL: {r['url']}\n\n{text}")
    return "\n\n---\n\n".join(parts)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--target", required=True)
    parser.add_argument("--slug", required=True)
    parser.add_argument("--sources-json", required=True)
    parser.add_argument("--out-root", default="datasets")
    parser.add_argument("--min-chars", type=int, default=1500)
    args = parser.parse_args()

    base = Path(args.out_root) / args.slug
    raw = base / "raw_sources"
    raw.mkdir(parents=True, exist_ok=True)
    sources = json.loads(Path(args.sources_json).read_text(encoding="utf-8"))

    records, errors = [], []
    for i, src in enumerate(sources, 1):
        print("[source]", i, src["title"], flush=True)
        try:
            text = pdf_text(src["url"]) if src.get("type") == "pdf" else html_text(src["url"])
            text = re.sub(r"\s+", " ", text).strip()
            if len(text) < args.min_chars:
                raise RuntimeError(f"too short {len(text)} chars")
            txt = raw / f"{i:02d}_{src['date']}_{safe_name(src['title'])}.txt"
            txt.write_text(text, encoding="utf-8")
            rec = {**src, "target": args.target, "text_file": str(txt), "transcript_chars": len(text)}
            records.append(rec)
            print(" ok chars", len(text), flush=True)
        except Exception as exc:
            errors.append({"source": src, "error": repr(exc)})
            print(" error", type(exc).__name__, exc, flush=True)

    records = sorted(records, key=lambda r: r["date"])
    cut = int(len(records) * 0.8)
    if len(records) > 1:
        cut = max(1, min(cut, len(records) - 1))
    train, test = records[:cut], records[cut:]

    write_jsonl(base / "all_sources.jsonl", records)
    write_jsonl(base / "train.jsonl", train)
    write_jsonl(base / "test.jsonl", test)
    (base / "train_corpus.txt").write_text(corpus(train), encoding="utf-8")
    (base / "test_corpus.txt").write_text(corpus(test), encoding="utf-8")
    (base / "errors.json").write_text(json.dumps(errors, ensure_ascii=False, indent=2), encoding="utf-8")

    meta = {
        "target": args.target,
        "slug": args.slug,
        "created_at": datetime.now().isoformat(),
        "unit": "web_transcript_document",
        "source_count": len(records),
        "train_count": len(train),
        "test_count": len(test),
        "train_chars": sum(r["transcript_chars"] for r in train),
        "test_chars": sum(r["transcript_chars"] for r in test),
        "split_policy": "Sort by source date; oldest 80% train, newest 20% test",
    }
    (base / "metadata.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    (base / "README.md").write_text(
        f"# {args.target} web transcript dataset\n\n"
        f"Sources: {len(records)}\nTrain: {len(train)}\nTest: {len(test)}\n"
        f"Train chars: {meta['train_chars']:,}\nTest chars: {meta['test_chars']:,}\n",
        encoding="utf-8",
    )
    print(json.dumps(meta, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
