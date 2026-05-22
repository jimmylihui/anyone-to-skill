#!/usr/bin/env python3
"""Extract InterviewSim-style Q&A pairs from a temporal transcript dataset.

Input dataset directory should contain:
  train.jsonl / test.jsonl manifests with `text_file`, `id`, `title`, `url`, `upload_date`.

Output:
  qa_train.jsonl
  qa_test.jsonl
  qa_all.jsonl
  qa_metadata.json

Example:
  export OPENAI_API_KEY=...
  python scripts/extract_interviewsim_qa.py --dataset datasets/andrej-karpathy --api openai --model gpt-4.1-mini

  export GEMINI_API_KEY=...
  python scripts/extract_interviewsim_qa.py --dataset datasets/andrej-karpathy --api gemini --model gemini-2.0-flash

  export OPENROUTER_API_KEY=...
  python scripts/extract_interviewsim_qa.py --dataset datasets/andrej-karpathy --api openrouter --model openrouter/owl-alpha
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import time
from pathlib import Path
from itertools import cycle

from openai import OpenAI

SYSTEM_PROMPT = """You are constructing an InterviewSim-style Q&A dataset.

Target personality: {target}.

You will receive a YouTube transcript chunk. Extract ONLY real interview/conversation Q&A pairs where:
- the question is asked by an interviewer, host, audience member, or another speaker;
- the answer is primarily by {target};
- both question and answer are supported by the transcript text.

Important rules:
- Do NOT invent questions.
- Do NOT convert lecture monologue sections into fake Q&A.
- If a chunk is a lecture, narration, summary video, or lacks a clear question-answer exchange, return an empty list.
- Clean filler words lightly, but preserve {target}'s meaning and phrasing.
- Answers should be complete enough to evaluate later, usually 2-12 sentences.
- If speaker identity is ambiguous, skip the pair.

Return strict JSON only:
{{
  "qa_pairs": [
    {{
      "question": "...",
      "answer": "...",
      "confidence": 0.0,
      "evidence": "short transcript phrase supporting the extraction"
    }}
  ]
}}
"""


def extract_openrouter_keys(path: Path | None) -> list[str]:
    keys: list[str] = []
    if path and path.exists():
        text = path.read_text(encoding="utf-8", errors="replace")
        keys.extend(re.findall(r"sk-or-v1-[A-Za-z0-9_-]+", text))
    env_many = os.environ.get("OPENROUTER_API_KEYS", "")
    if env_many:
        keys.extend([k.strip() for k in re.split(r"[,\s]+", env_many) if k.strip()])
    env_one = os.environ.get("OPENROUTER_API_KEY", "")
    if env_one:
        keys.append(env_one.strip())
    seen = set()
    unique = []
    for key in keys:
        if key and key not in seen:
            seen.add(key)
            unique.append(key)
    return unique


def build_clients(args) -> tuple[list[OpenAI], str]:
    api = args.api
    if api == "openai":
        key = os.environ.get("OPENAI_API_KEY")
        if not key:
            raise SystemExit("OPENAI_API_KEY is missing")
        return [OpenAI(api_key=key)], "gpt-4.1-mini"
    if api == "gemini":
        key = os.environ.get("GEMINI_API_KEY")
        if not key:
            raise SystemExit("GEMINI_API_KEY is missing")
        return [OpenAI(
            api_key=key,
            base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
        )], "gemini-2.0-flash"
    if api == "glm":
        key = os.environ.get("GLM_API_KEY")
        if not key:
            raise SystemExit("GLM_API_KEY is missing")
        return [OpenAI(api_key=key, base_url="https://open.bigmodel.cn/api/paas/v4/")], "glm-4-flash"
    if api == "openrouter":
        keys = extract_openrouter_keys(args.openrouter_key_file)
        if not keys:
            raise SystemExit("OPENROUTER_API_KEY is missing and no keys found in --openrouter-key-file")
        print(f"[keys] loaded {len(keys)} OpenRouter keys", flush=True)
        clients = [OpenAI(api_key=key, base_url="https://openrouter.ai/api/v1") for key in keys]
        return clients, "openrouter/owl-alpha"
    raise SystemExit(f"Unsupported api: {api}")

def load_manifest(dataset: Path, split: str) -> list[dict]:
    path = dataset / f"{split}.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def chunks(text: str, chunk_chars: int, overlap: int):
    start = 0
    while start < len(text):
        end = min(len(text), start + chunk_chars)
        yield start, end, text[start:end]
        if end == len(text):
            break
        start = max(0, end - overlap)


def parse_json(raw: str) -> dict:
    raw = raw.strip()
    raw = re.sub(r"^```(?:json)?\s*", "", raw)
    raw = re.sub(r"\s*```$", "", raw)
    return json.loads(raw)


def make_id(split: str, video_id: str, chunk_index: int, question: str, answer: str) -> str:
    digest = hashlib.sha1((video_id + question + answer).encode("utf-8")).hexdigest()[:12]
    return f"{split}_{video_id}_{chunk_index:03d}_{digest}"


def extract_chunk(client_iter, model: str, target: str, meta: dict, chunk_index: int, start: int, end: int, text: str, retries: int) -> dict:
    user = f"""Video title: {meta.get('title')}
Upload date: {meta.get('upload_date')}
URL: {meta.get('url')}
Chunk: {chunk_index}, character range {start}-{end}

Transcript chunk:
<<<TRANSCRIPT
{text}
TRANSCRIPT>>>"""
    for attempt in range(retries):
        try:
            client = next(client_iter)
            response = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT.format(target=target)},
                    {"role": "user", "content": user},
                ],
                temperature=0.1,
                max_tokens=5000,
            )
            return parse_json(response.choices[0].message.content)
        except Exception:
            if attempt == retries - 1:
                raise
            time.sleep(2 * (attempt + 1))
    return {"qa_pairs": []}


def process_split(args, client_iter, model: str, split: str) -> int:
    rows = load_manifest(args.dataset, split)
    out_path = args.dataset / f"qa_{split}.jsonl"
    err_path = args.dataset / f"qa_{split}_errors.jsonl"
    done = set()
    done_chunks = set()
    if out_path.exists() and not args.overwrite:
        for line in out_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                done.add((rec["video_id"], rec["chunk_index"], rec["question"]))
                done_chunks.add((rec["video_id"], rec["chunk_index"]))
    if args.overwrite:
        out_path.write_text("", encoding="utf-8")
        err_path.write_text("", encoding="utf-8")

    written = 0
    with out_path.open("a", encoding="utf-8") as out, err_path.open("a", encoding="utf-8") as err:
        for video_number, meta in enumerate(rows, 1):
            text = Path(meta["text_file"]).read_text(encoding="utf-8")
            chunk_list = list(chunks(text, args.chunk_chars, args.overlap_chars))
            if args.max_chunks_per_video:
                chunk_list = chunk_list[: args.max_chunks_per_video]
            print(f"[{split}] video {video_number}/{len(rows)} {meta.get('upload_date')} {meta['id']} chunks={len(chunk_list)} {meta['title'][:70]}", flush=True)
            for chunk_index, (start, end, chunk_text) in enumerate(chunk_list, 1):
                if (meta["id"], chunk_index) in done_chunks and not args.overwrite:
                    print(f"  chunk {chunk_index}/{len(chunk_list)} skip=already_done", flush=True)
                    continue
                try:
                    data = extract_chunk(client_iter, model, args.target, meta, chunk_index, start, end, chunk_text, args.retries)
                    pairs = data.get("qa_pairs", []) if isinstance(data, dict) else []
                    kept = 0
                    for pair in pairs:
                        question = str(pair.get("question", "")).strip()
                        answer = str(pair.get("answer", "")).strip()
                        if len(question) < 8 or len(answer) < 40:
                            continue
                        key = (meta["id"], chunk_index, question)
                        if key in done:
                            continue
                        rec = {
                            "id": make_id(split, meta["id"], chunk_index, question, answer),
                            "split": split,
                            "target": args.target,
                            "video_id": meta["id"],
                            "video_title": meta["title"],
                            "url": meta["url"],
                            "upload_date": meta.get("upload_date"),
                            "channel": meta.get("channel"),
                            "chunk_index": chunk_index,
                            "char_start": start,
                            "char_end": end,
                            "question": question,
                            "answer": answer,
                            "confidence": pair.get("confidence"),
                            "evidence": str(pair.get("evidence", "")).strip(),
                        }
                        out.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        out.flush()
                        done.add(key)
                        done_chunks.add((meta["id"], chunk_index))
                        kept += 1
                        written += 1
                    print(f"  chunk {chunk_index}/{len(chunk_list)} extracted={len(pairs)} kept={kept}", flush=True)
                except Exception as exc:
                    err.write(json.dumps({"split": split, "video_id": meta["id"], "chunk_index": chunk_index, "error": repr(exc)}, ensure_ascii=False) + "\n")
                    err.flush()
                    print(f"  chunk {chunk_index}/{len(chunk_list)} ERROR {type(exc).__name__}: {exc}", flush=True)
                time.sleep(args.sleep)
    return written


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract InterviewSim-style Q&A pairs from YouTube transcript splits")
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--target", default="Andrej Karpathy")
    parser.add_argument("--api", choices=["openai", "gemini", "glm", "openrouter"], default="openai")
    parser.add_argument("--model", default=None)
    parser.add_argument("--chunk-chars", type=int, default=9000)
    parser.add_argument("--overlap-chars", type=int, default=800)
    parser.add_argument("--max-chunks-per-video", type=int, default=None)
    parser.add_argument("--sleep", type=float, default=0.4)
    parser.add_argument("--retries", type=int, default=3)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--openrouter-key-file", type=Path, default=None, help="Python/text file containing OpenRouter keys")
    args = parser.parse_args()

    clients, default_model = build_clients(args)
    client_iter = cycle(clients)
    model = args.model or default_model
    args.dataset.mkdir(parents=True, exist_ok=True)

    counts = {split: process_split(args, client_iter, model, split) for split in ["train", "test"]}

    all_rows = []
    for split in ["train", "test"]:
        path = args.dataset / f"qa_{split}.jsonl"
        if path.exists():
            all_rows.extend(json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip())
    (args.dataset / "qa_all.jsonl").write_text("\n".join(json.dumps(row, ensure_ascii=False) for row in all_rows) + ("\n" if all_rows else ""), encoding="utf-8")

    meta = {
        "target": args.target,
        "api": args.api,
        "model": model,
        "construction": "LLM extraction of interviewer-question / target-answer pairs from temporally split YouTube transcripts",
        "train_qa_count": sum(1 for row in all_rows if row["split"] == "train"),
        "test_qa_count": sum(1 for row in all_rows if row["split"] == "test"),
        "total_qa_count": len(all_rows),
        "newly_written": counts,
        "chunk_chars": args.chunk_chars,
        "overlap_chars": args.overlap_chars,
        "strictness": "Skip lectures, summaries, monologues, and ambiguous speaker turns.",
    }
    (args.dataset / "qa_metadata.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(meta, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
