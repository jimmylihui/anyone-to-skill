#!/usr/bin/env python3
"""Run chronological-context variants in parallel for the strict benchmark."""

from __future__ import annotations

import argparse
import concurrent.futures as futures
import json
import re
import subprocess
import threading
import time
from collections import defaultdict
from pathlib import Path

import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_interviewsim_multiperson_eval import extract_openrouter_keys, read_jsonl, select_tests


class OpenRouterPool:
    def __init__(self, keys: list[str], model: str, max_time: int = 90):
        self.keys = keys
        self.model = model
        self.max_time = max_time
        self.lock = threading.Lock()
        self.i = 0

    def next_key(self) -> str:
        with self.lock:
            key = self.keys[self.i % len(self.keys)]
            self.i += 1
            return key

    def call(self, prompt: str, temperature: float, max_tokens: int, retries: int = 3) -> str:
        payload = json.dumps({
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": temperature,
            "max_tokens": max_tokens,
        })
        last = ""
        for attempt in range(retries):
            cmd = [
                "curl", "-sS", "--max-time", str(self.max_time),
                "https://openrouter.ai/api/v1/chat/completions",
                "-H", "Authorization: Bearer " + self.next_key(),
                "-H", "Content-Type: application/json",
                "-H", "HTTP-Referer: https://douslab.uga.edu",
                "-H", "X-Title: chronological-variants",
                "-d", payload,
            ]
            try:
                proc = subprocess.run(cmd, text=True, capture_output=True, timeout=self.max_time + 10)
                if proc.returncode != 0:
                    raise RuntimeError((proc.stderr or proc.stdout)[:800])
                data = json.loads(proc.stdout)
                if "error" in data:
                    raise RuntimeError(str(data["error"])[:800])
                return data["choices"][0]["message"]["content"].strip()
            except Exception as exc:  # noqa: BLE001
                last = f"{type(exc).__name__}: {exc}"
                time.sleep(1.5 * (attempt + 1))
        raise RuntimeError(last)


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")


def format_examples(rows: list[dict], max_chars: int) -> str:
    parts = []
    for i, row in enumerate(rows, 1):
        parts.append(f"Example {i}\nQ: {row['question']}\nA: {row['answer']}")
    text = "\n\n".join(parts)
    if len(text) > max_chars:
        text = text[:max_chars] + "\n\n[TRUNCATED]"
    return text


def answer_prompt(target: str, examples: list[dict], question: str, max_chars: int) -> str:
    return f"""You are simulating {target} using chronological historical interview Q&A from the same person.

Historical examples:
{format_examples(examples, max_chars)}

Held-out interview question:
{question}

Answer as {target} would answer in an interview. Use the examples for worldview, answer content, and speaking style. If the held-out question is context-dependent, avoid inventing missing facts. Do not mention examples or that you are an AI."""


def judge_prompt(question: str, real: str, pred: str) -> str:
    return f"""You are evaluating personality simulation against a held-out real interview answer.

Question:
{question}

Real held-out answer:
{real}

Generated answer:
{pred}

Score content similarity from 1 to 5:
5 = highly similar meaning and key ideas
4 = mostly similar with minor omissions
3 = moderate overlap
2 = weak overlap or mostly generic
1 = contradiction or missing the real content

Return strict JSON: {{"score": 1, "reason": "short reason"}}"""


def parse_score(raw: str) -> tuple[int | None, str]:
    txt = re.sub(r"^```(?:json)?\s*", "", raw.strip())
    txt = re.sub(r"\s*```$", "", txt)
    try:
        data = json.loads(txt)
        score = int(data.get("score"))
        if 1 <= score <= 5:
            return score, str(data.get("reason", ""))
    except Exception:
        pass
    m = re.search(r'"?score"?\s*[:=]\s*([1-5])', txt, re.I) or re.search(r"\b([1-5])\b", txt)
    if m:
        return int(m.group(1)), txt[:500]
    return None, "judge_parse_error: " + txt[:500]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", type=Path, default=Path("datasets/interviewsim_style_balanced_benchmark"))
    ap.add_argument("--train-file", default="qa_train_nonknowledge_style_clean_postmin10.jsonl")
    ap.add_argument("--test-file", default="qa_test_nonknowledge_style_clean_postmin10.jsonl")
    ap.add_argument("--variant", choices=["first", "recent", "all"], required=True)
    ap.add_argument("--chrono-examples", type=int, default=80)
    ap.add_argument("--max-context-chars", type=int, default=60000)
    ap.add_argument("--model", default="openrouter/owl-alpha")
    ap.add_argument("--openrouter-key-file", type=Path, default=Path("/home/myid/jl57095/TwinMarket/openrouter_caption_with_P_wave.py"))
    ap.add_argument("--workers", type=int, default=64)
    ap.add_argument("--retries", type=int, default=3)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    train = read_jsonl(args.dataset / args.train_file)
    test = read_jsonl(args.dataset / args.test_file)
    train_by = defaultdict(list)
    for row in sorted(train, key=lambda r: (r.get("date", ""), r.get("id", ""))):
        train_by[row["subject_id"]].append(row)
    test_rows = select_tests(test, train_by, 0, 57095)
    keys = extract_openrouter_keys(args.openrouter_key_file)
    if not keys:
        raise SystemExit("No OpenRouter keys found")
    pool = OpenRouterPool(keys, args.model)

    out_dir = args.dataset / "interviewsim_runs"
    out_path = out_dir / f"chronological_{args.variant}_test_nonknowledge_style_clean_postmin10_parallel_predictions.jsonl"
    rows = [] if args.overwrite or not out_path.exists() else read_jsonl(out_path)
    done = {row["test_id"] for row in rows if isinstance(row.get("content_similarity_score"), int)}
    tasks = [row for row in test_rows if row["id"] not in done]
    print(f"variant={args.variant} tasks={len(tasks)} existing={len(rows)} output={out_path}", flush=True)

    def context_for(sid: str) -> list[dict]:
        rows_for = train_by[sid]
        if args.variant == "all":
            return rows_for
        if args.variant == "recent":
            return rows_for[-args.chrono_examples:]
        return rows_for[:args.chrono_examples]

    def run_one(item: dict) -> dict:
        sid = item["subject_id"]
        target = item.get("target") or item.get("subject_slug") or sid
        context = context_for(sid)
        try:
            pred = pool.call(answer_prompt(target, context, item["question"], args.max_context_chars), 0.3, 900, args.retries)
            score, reason = parse_score(pool.call(judge_prompt(item["question"], item["answer"], pred), 0.0, 300, args.retries))
            return {
                "method": f"chronological_{args.variant}",
                "test_id": item["id"],
                "subject_id": sid,
                "subject_slug": item.get("subject_slug"),
                "target": target,
                "category": item.get("person_category"),
                "question": item["question"],
                "real_answer": item["answer"],
                "generated_answer": pred,
                "url": item.get("url"),
                "context_ids": [row["id"] for row in context],
                "content_similarity_score": score,
                "content_similarity_reason": reason,
            }
        except Exception as exc:  # noqa: BLE001
            return {
                "method": f"chronological_{args.variant}",
                "test_id": item["id"],
                "subject_id": sid,
                "target": target,
                "question": item["question"],
                "real_answer": item["answer"],
                "generated_answer": "",
                "context_ids": [row["id"] for row in context],
                "error": f"{type(exc).__name__}: {exc}",
            }

    with futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(run_one, item): item for item in tasks}
        for n, fut in enumerate(futures.as_completed(futs), 1):
            rec = fut.result()
            rows.append(rec)
            write_jsonl(out_path, rows)
            print(f"done {n}/{len(tasks)} score={rec.get('content_similarity_score')} err={bool(rec.get('error'))}", flush=True)

    scores = [row["content_similarity_score"] for row in rows if isinstance(row.get("content_similarity_score"), int)]
    print(json.dumps({
        "method": f"chronological_{args.variant}",
        "predictions": len(rows),
        "errors": sum(1 for row in rows if row.get("error")),
        "judged": len(scores),
        "avg_content_similarity": round(sum(scores) / len(scores), 3) if scores else None,
        "output": str(out_path),
    }), flush=True)


if __name__ == "__main__":
    main()
