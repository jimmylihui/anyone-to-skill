#!/usr/bin/env python3
"""Refine existing anchored predictions with skill + retrieved context."""

from __future__ import annotations

import argparse
import concurrent.futures as futures
import json
import re
import subprocess
import threading
import time
from pathlib import Path

import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_interviewsim_multiperson_eval import extract_openrouter_keys, format_examples, read_jsonl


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
                "-H", "X-Title: anchored-refiner",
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


def refine_prompt(target: str, skill_text: str, context: list[dict], question: str, draft: str) -> str:
    return f"""Refine this draft interview answer for {target}.

Goal: improve likely content similarity to the real interview answer. Do minimal editing, not a full rewrite.

Question:
{question}

Current draft answer:
{draft}

Retrieved historical examples:
{format_examples(context)}

SKILL.md:
{skill_text[:7000]}

Refinement rules:
- Keep the draft if it is already grounded and plausible.
- Remove or soften unsupported facts, names, events, policies, opponents, or biography.
- If retrieved examples clearly support a more specific stance, add that stance compactly.
- For context-dependent or elliptical questions, prefer a short bounded answer over invented detail.
- Preserve the person's interview voice and natural length.

Write only the final answer as {target}. Do not mention refining, skill, retrieval, examples, or that you are an AI."""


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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", type=Path, default=Path("datasets/interviewsim_style_balanced_benchmark"))
    ap.add_argument("--train-file", default="qa_train_nonknowledge_style_clean_postmin10.jsonl")
    ap.add_argument("--test-file", default="qa_test_nonknowledge_style_clean_postmin10.jsonl")
    ap.add_argument("--source-predictions", default="interviewsim_runs/skill_memory_anchored_test_nonknowledge_style_clean_postmin10_policyv2_anchor_parallel_predictions.jsonl")
    ap.add_argument("--output-name", default="skill_memory_refined_test_nonknowledge_style_clean_postmin10_policyv2_parallel_predictions.jsonl")
    ap.add_argument("--openrouter-key-file", type=Path, default=Path("/home/myid/jl57095/TwinMarket/openrouter_caption_with_P_wave.py"))
    ap.add_argument("--model", default="openrouter/owl-alpha")
    ap.add_argument("--workers", type=int, default=64)
    ap.add_argument("--retries", type=int, default=3)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    train = read_jsonl(args.dataset / args.train_file)
    test = {row["id"]: row for row in read_jsonl(args.dataset / args.test_file)}
    train_by_id = {row["id"]: row for row in train}
    src = read_jsonl(args.dataset / args.source_predictions)
    keys = extract_openrouter_keys(args.openrouter_key_file)
    if not keys:
        raise SystemExit("No OpenRouter keys found")
    pool = OpenRouterPool(keys, args.model)

    out_path = args.dataset / "interviewsim_runs" / args.output_name
    rows = [] if args.overwrite or not out_path.exists() else read_jsonl(out_path)
    done = {row["test_id"] for row in rows if isinstance(row.get("content_similarity_score"), int)}
    tasks = [row for row in src if row["test_id"] not in done]
    print(f"tasks={len(tasks)} existing={len(rows)} output={out_path}", flush=True)

    def run_one(row: dict) -> dict:
        test_row = test[row["test_id"]]
        context = [train_by_id[cid] for cid in row.get("context_ids", []) if cid in train_by_id]
        skill_path = Path(row["skill_path"])
        skill_text = skill_path.read_text(encoding="utf-8", errors="replace")
        target = row.get("target") or test_row.get("target") or test_row.get("subject_slug")
        try:
            pred = pool.call(
                refine_prompt(target, skill_text, context, test_row["question"], row["generated_answer"]),
                0.2,
                900,
                args.retries,
            )
            score, reason = parse_score(pool.call(judge_prompt(test_row["question"], test_row["answer"], pred), 0.0, 300, args.retries))
            out = row.copy()
            out["method"] = "skill_memory_refined"
            out["source_method"] = row.get("method")
            out["source_generated_answer"] = row.get("generated_answer")
            out["source_content_similarity_score"] = row.get("content_similarity_score")
            out["generated_answer"] = pred
            out["content_similarity_score"] = score
            out["content_similarity_reason"] = reason
            return out
        except Exception as exc:  # noqa: BLE001
            out = row.copy()
            out["method"] = "skill_memory_refined"
            out["error"] = f"{type(exc).__name__}: {exc}"
            return out

    with futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(run_one, row): row for row in tasks}
        for n, fut in enumerate(futures.as_completed(futs), 1):
            rec = fut.result()
            rows.append(rec)
            out_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
            print(f"done {n}/{len(tasks)} score={rec.get('content_similarity_score')} src={rec.get('source_content_similarity_score')} err={bool(rec.get('error'))}", flush=True)

    scores = [r["content_similarity_score"] for r in rows if isinstance(r.get("content_similarity_score"), int)]
    print(json.dumps({
        "method": "skill_memory_refined",
        "predictions": len(rows),
        "errors": sum(1 for r in rows if r.get("error")),
        "judged": len(scores),
        "avg_content_similarity": round(sum(scores) / len(scores), 3) if scores else None,
        "output": str(out_path),
    }), flush=True)


if __name__ == "__main__":
    main()
