#!/usr/bin/env python3
"""Anonymous scored selector over multiple method candidates."""

from __future__ import annotations

import argparse
import concurrent.futures as futures
import json
import random
import re
import subprocess
import threading
import time
from pathlib import Path


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def load_keys(path: Path) -> list[str]:
    text = path.read_text(encoding="utf-8", errors="ignore")
    keys = []
    for key in re.findall(r"sk-or-v1-[A-Za-z0-9_-]+", text):
        if key not in keys:
            keys.append(key)
    return keys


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
                "-H", "X-Title: anonymous-method-selector",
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


def parse_json(raw: str) -> dict:
    txt = re.sub(r"^```(?:json)?\s*", "", raw.strip())
    txt = re.sub(r"\s*```$", "", txt)
    try:
        return json.loads(txt)
    except Exception:
        match = re.search(r"\{.*\}", txt, re.S)
        if match:
            try:
                return json.loads(match.group(0))
            except Exception:
                return {}
    return {}


def parse_score(raw: str) -> tuple[int | None, str]:
    data = parse_json(raw)
    try:
        score = int(data.get("score"))
        if 1 <= score <= 5:
            return score, str(data.get("reason", ""))
    except Exception:
        pass
    m = re.search(r'"?score"?\s*[:=]\s*([1-5])', raw, re.I) or re.search(r"\b([1-5])\b", raw)
    if m:
        return int(m.group(1)), raw[:500]
    return None, "judge_parse_error: " + raw[:500]


def selector_prompt(target: str, question: str, labeled: list[tuple[str, str]]) -> str:
    candidates = "\n\n".join(f"Candidate {label}:\n{answer}" for label, answer in labeled)
    labels = "|".join(label for label, _ in labeled)
    return f"""You are selecting the candidate answer most likely to match {target}'s real interview answer.

You do NOT see the real answer. Do not infer from candidate labels; labels are anonymous.

First score each candidate's expected content match from 1 to 5 using:
- Directness to the exact question
- Specific but supported stance
- Avoidance of invented facts when context is missing
- Natural interview length and answer shape
- Person-specific phrasing or recurring idea, not generic filler

Then choose the best candidate. For very short or context-dependent questions, prefer bounded answers that do not invent missing context. For broad self-contained questions, prefer answers with a concrete stance and enough substance.

Question:
{question}

{candidates}

Return strict JSON only:
{{"scores": {{"A": 1, "B": 1}}, "choice": "{labels}", "reason": "short reason"}}"""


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
    ap.add_argument("--test-file", default="qa_test_nonknowledge_style_clean_postmin10.jsonl")
    ap.add_argument("--openrouter-key-file", type=Path, default=Path("/home/myid/jl57095/TwinMarket/openrouter_caption_with_P_wave.py"))
    ap.add_argument("--model", default="openrouter/owl-alpha")
    ap.add_argument("--workers", type=int, default=64)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    runs = args.dataset / "interviewsim_runs"
    files = {
        "router": runs / "skill_memory_router_doyouthink_test_nonknowledge_style_clean_postmin10_policyv2_parallel_predictions.jsonl",
        "anchored": runs / "skill_memory_anchored_test_nonknowledge_style_clean_postmin10_policyv2_anchor_parallel_predictions.jsonl",
        "chronological": runs / "chronological_test_nonknowledge_parallel_predictions.jsonl",
        "interviewsim": runs / "interviewsim_test_nonknowledge_parallel_predictions.jsonl",
    }
    candidates_by_id: dict[str, dict[str, dict]] = {}
    for name, path in files.items():
        for row in read_jsonl(path):
            candidates_by_id.setdefault(row["test_id"], {})[name] = row

    tests = {row["id"]: row for row in read_jsonl(args.dataset / args.test_file)}
    keys = load_keys(args.openrouter_key_file)
    if not keys:
        raise SystemExit("No OpenRouter keys found")
    pool = OpenRouterPool(keys, args.model)

    out_path = runs / "method_selected_scored_test_nonknowledge_style_clean_postmin10_policyv2_parallel_predictions.jsonl"
    rows = [] if args.overwrite or not out_path.exists() else read_jsonl(out_path)
    done = {row["test_id"] for row in rows if isinstance(row.get("content_similarity_score"), int)}
    tasks = [tid for tid in sorted(tests) if tid not in done and len(candidates_by_id.get(tid, {})) == 4]
    print(f"tasks={len(tasks)} existing={len(rows)} output={out_path}", flush=True)

    def run_one(tid: str) -> dict:
        test = tests[tid]
        cand_rows = candidates_by_id[tid]
        target = test.get("target") or test.get("subject_slug") or cand_rows["router"].get("target")
        method_names = list(cand_rows)
        rng = random.Random(tid)
        rng.shuffle(method_names)
        labels = ["A", "B", "C", "D"]
        label_to_method = dict(zip(labels, method_names))
        labeled = [(label, cand_rows[method].get("generated_answer", "")) for label, method in label_to_method.items()]
        try:
            raw = pool.call(selector_prompt(target, test["question"], labeled), 0.0, 400)
            data = parse_json(raw)
            choice = str(data.get("choice", "A")).strip().upper()[:1]
            if choice not in label_to_method:
                choice = "A"
            method = label_to_method[choice]
            pred = cand_rows[method].get("generated_answer", "")
            score, reason = parse_score(pool.call(judge_prompt(test["question"], test["answer"], pred), 0.0, 300))
            rec = cand_rows[method].copy()
            rec["method"] = "method_selected_scored"
            rec["selected_from"] = method
            rec["selected_label"] = choice
            rec["selector_scores"] = data.get("scores")
            rec["selector_reason"] = str(data.get("reason", ""))[:500]
            rec["content_similarity_score"] = score
            rec["content_similarity_reason"] = reason
            return rec
        except Exception as exc:  # noqa: BLE001
            return {
                "method": "method_selected_scored",
                "test_id": tid,
                "subject_id": test.get("subject_id"),
                "target": target,
                "question": test.get("question"),
                "real_answer": test.get("answer"),
                "generated_answer": "",
                "error": f"{type(exc).__name__}: {exc}",
            }

    with futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(run_one, tid): tid for tid in tasks}
        for n, fut in enumerate(futures.as_completed(futs), 1):
            rec = fut.result()
            rows.append(rec)
            out_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
            print(f"done {n}/{len(tasks)} choice={rec.get('selected_from')} score={rec.get('content_similarity_score')} err={bool(rec.get('error'))}", flush=True)

    scores = [r["content_similarity_score"] for r in rows if isinstance(r.get("content_similarity_score"), int)]
    print(json.dumps({
        "method": "method_selected_scored",
        "predictions": len(rows),
        "errors": sum(1 for r in rows if r.get("error")),
        "judged": len(scores),
        "avg_content_similarity": round(sum(scores) / len(scores), 3) if scores else None,
        "output": str(out_path),
    }), flush=True)


if __name__ == "__main__":
    main()
