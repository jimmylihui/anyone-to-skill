#!/usr/bin/env python3
"""ProTeGi/Reflexion-style optimizer for persona policy skills.

This script never uses the held-out test set for optimization. It splits the
training QA per subject into an inner train/validation set, evaluates current
skills on validation, generates textual critiques from low-score examples, asks
the LLM to mutate the skill, then re-evaluates and keeps the better skill.
"""

from __future__ import annotations

import argparse
import concurrent.futures as futures
import json
import random
import re
import shutil
import subprocess
import threading
import time
from collections import Counter, defaultdict
from pathlib import Path


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + ("\n" if rows else ""), encoding="utf-8")


def slugify(text: str) -> str:
    text = re.sub(r"[^a-zA-Z0-9]+", "-", (text or "subject").strip().lower()).strip("-")
    return text or "subject"


def extract_keys(path: Path) -> list[str]:
    text = path.read_text(encoding="utf-8", errors="ignore")
    keys = []
    for key in re.findall(r"sk-or-v1-[A-Za-z0-9_-]+", text):
        if key not in keys:
            keys.append(key)
    return keys


class OpenRouterPool:
    def __init__(self, keys: list[str], model: str, max_time: int = 35):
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

    def call(self, prompt: str, temperature: float = 0.2, max_tokens: int = 1200, retries: int = 3) -> str:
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
                "-H", "X-Title: skill-reflexion-optimizer",
                "-d", payload,
            ]
            try:
                proc = subprocess.run(cmd, text=True, capture_output=True, timeout=self.max_time + 5)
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
    match = re.search(r'"?score"?\s*[:=]\s*([1-5])', txt, re.I) or re.search(r"\b([1-5])\b", txt)
    if match:
        return int(match.group(1)), txt[:500]
    return None, "judge_parse_error: " + txt[:500]


def format_examples(rows: list[dict], max_examples: int = 12) -> str:
    parts = []
    for i, row in enumerate(rows[:max_examples], 1):
        parts.append(f"Example {i}\nQ: {row['question']}\nA: {row['answer']}")
    return "\n\n".join(parts)


def skill_answer_prompt(target: str, skill: str, train_context: list[dict], question: str) -> str:
    return f"""Use this skill and retrieved training examples to simulate {target}.

SKILL:
{skill}

Retrieved training examples:
{format_examples(train_context)}

Validation interview question:
{question}

Answer as {target} would answer in an interview. Use the skill for answer policy and the examples for grounding. Do not mention the skill or examples."""


def judge_prompt(question: str, real: str, pred: str) -> str:
    return f"""You are evaluating personality simulation against a real validation interview answer.

Question:
{question}

Real answer:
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


def critique_prompt(target: str, skill: str, failures: list[dict]) -> str:
    failure_text = "\n\n".join(
        f"Failure {i}\nQ: {row['question']}\nReal: {row['real_answer']}\nGenerated: {row['generated_answer']}\nScore: {row['score']}\nJudge reason: {row['reason']}"
        for i, row in enumerate(failures, 1)
    )
    return f"""You are improving a reusable interview simulation skill for {target}.

Current skill:
{skill}

Low-scoring validation failures:
{failure_text}

Write a concise Reflexion / textual-gradient critique. Identify:
1. Which answer policies are missing or misleading.
2. Which question types need more specific rules.
3. Which unsupported facts or generic habits should be avoided.
4. Concrete edits to make the skill more likely to match validation answers.

Do not rewrite the skill yet. Return bullet points only."""


def mutate_prompt(target: str, skill: str, critique: str, inner_train: list[dict]) -> str:
    return f"""Create a compact Skill Improvement Addendum for simulating {target}.

Goal: improve validation content similarity while preserving generalization. Do not memorize validation answers. Use only stable patterns from the current skill, critique, and inner-training examples.

Current skill:
{skill}

Critique / textual gradient:
{critique}

Inner-training examples:
{format_examples(inner_train, max_examples=18)}

Return only a Markdown addendum under 700 words. Do not rewrite the whole skill.

Required format:

## Reflexion Skill Addendum

### Priority Fixes
- ...

### Question-Type Corrections
- ...

### Stronger Boundaries
- ...

### Response Rules To Override Earlier Skill
- ...

Make rules concrete and operational. Avoid adding one-off facts unless they are repeated stable patterns."""


def split_subject_rows(rows: list[dict], val_n: int, seed: int) -> tuple[list[dict], list[dict]]:
    rng = random.Random(seed)
    shuffled = rows[:]
    rng.shuffle(shuffled)
    val = shuffled[: min(val_n, max(1, len(shuffled) // 4))]
    train = [row for row in rows if row not in val]
    return train, val


def lexical_retrieve(train_rows: list[dict], question: str, k: int = 8) -> list[dict]:
    q_terms = set(w.lower() for w in re.findall(r"\w+", question) if len(w) > 2)
    scored = []
    for row in train_rows:
        text = row["question"] + " " + row["answer"]
        terms = set(w.lower() for w in re.findall(r"\w+", text) if len(w) > 2)
        scored.append((len(q_terms & terms) / max(1, len(q_terms)), row))
    scored.sort(key=lambda item: item[0], reverse=True)
    return [row for _, row in scored[:k]]


def evaluate_subject(pool: OpenRouterPool, target: str, skill: str, inner_train: list[dict], val_rows: list[dict], workers: int, retries: int) -> list[dict]:
    def run_one(row: dict) -> dict:
        context = lexical_retrieve(inner_train, row["question"], 8)
        try:
            pred = pool.call(skill_answer_prompt(target, skill, context, row["question"]), 0.3, 800, retries)
            score, reason = parse_score(pool.call(judge_prompt(row["question"], row["answer"], pred), 0.0, 260, retries))
            return {
                "id": row["id"],
                "question": row["question"],
                "real_answer": row["answer"],
                "generated_answer": pred,
                "score": score,
                "reason": reason,
            }
        except Exception as exc:  # noqa: BLE001
            return {
                "id": row["id"],
                "question": row["question"],
                "real_answer": row["answer"],
                "generated_answer": "",
                "score": None,
                "reason": f"{type(exc).__name__}: {exc}",
            }

    with futures.ThreadPoolExecutor(max_workers=workers) as ex:
        return list(ex.map(run_one, val_rows))


def avg_score(rows: list[dict]) -> float:
    scores = [row["score"] for row in rows if isinstance(row.get("score"), int)]
    return sum(scores) / len(scores) if scores else 0.0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", type=Path, default=Path("datasets/interviewsim_style_balanced_benchmark"))
    ap.add_argument("--train-file", default="qa_train_nonknowledge_style_clean_postmin10.jsonl")
    ap.add_argument("--skill-dir-name", default="style_clean_postmin10_policy_skills")
    ap.add_argument("--output-dir-name", default="style_clean_postmin10_policy_skills_reflexion_opt")
    ap.add_argument("--openrouter-key-file", type=Path, default=Path("/home/myid/jl57095/TwinMarket/openrouter_caption_with_P_wave.py"))
    ap.add_argument("--model", default="openrouter/owl-alpha")
    ap.add_argument("--subjects", type=int, default=5)
    ap.add_argument("--val-n", type=int, default=4)
    ap.add_argument("--eval-workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=57095)
    ap.add_argument("--retries", type=int, default=3)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    keys = extract_keys(args.openrouter_key_file)
    if not keys:
        raise SystemExit("No OpenRouter keys found")
    pool = OpenRouterPool(keys, args.model)

    train_rows = read_jsonl(args.dataset / args.train_file)
    by_subject = defaultdict(list)
    names = {}
    for row in train_rows:
        by_subject[row["subject_id"]].append(row)
        names.setdefault(row["subject_id"], row.get("target") or row.get("subject_slug") or row["subject_id"])

    subject_ids = [sid for sid, rows in by_subject.items() if len(rows) >= args.val_n + 6]
    subject_ids.sort(key=lambda sid: (-len(by_subject[sid]), names[sid]))
    if args.subjects:
        subject_ids = subject_ids[: args.subjects]

    src_dir = args.dataset / args.skill_dir_name
    out_dir = args.dataset / args.output_dir_name
    out_dir.mkdir(parents=True, exist_ok=True)
    report_rows = []

    for sid in subject_ids:
        target = names[sid]
        src_matches = list(src_dir.glob(f"*__{sid}.md"))
        if not src_matches:
            print(f"skip missing skill sid={sid} target={target}", flush=True)
            continue
        src_skill_path = src_matches[0]
        out_skill_path = out_dir / src_skill_path.name
        if out_skill_path.exists() and not args.force:
            print(f"skip existing sid={sid} target={target}", flush=True)
            continue

        inner_train, val_rows = split_subject_rows(by_subject[sid], args.val_n, args.seed + len(report_rows))
        skill = src_skill_path.read_text(encoding="utf-8", errors="replace")
        print(f"[subject] {target} sid={sid} train={len(inner_train)} val={len(val_rows)}", flush=True)
        base_eval = evaluate_subject(pool, target, skill, inner_train, val_rows, args.eval_workers, args.retries)
        base_avg = avg_score(base_eval)
        failures = sorted([row for row in base_eval if not isinstance(row.get("score"), int) or row["score"] <= 2], key=lambda r: (r.get("score") or 0))[:4]
        if not failures:
            failures = sorted(base_eval, key=lambda row: row.get("score") or 0)[:2]
        error = None
        critique = ""
        mutated = skill
        mut_eval = []
        mut_avg = 0.0
        try:
            critique = pool.call(critique_prompt(target, skill, failures), 0.2, 1000, args.retries)
            addendum = pool.call(mutate_prompt(target, skill, critique, inner_train), 0.25, 900, args.retries)
            mutated = skill.rstrip() + "\n\n" + addendum.strip() + "\n"
            mut_eval = evaluate_subject(pool, target, mutated, inner_train, val_rows, args.eval_workers, args.retries)
            mut_avg = avg_score(mut_eval)
        except Exception as exc:  # noqa: BLE001
            error = f"{type(exc).__name__}: {exc}"
            mut_eval = []
            mut_avg = 0.0

        chosen = mutated if (error is None and mut_avg >= base_avg) else skill
        out_skill_path.write_text(chosen.rstrip() + "\n", encoding="utf-8")
        meta = {
            "subject_id": sid,
            "target": target,
            "source_skill": str(src_skill_path),
            "output_skill": str(out_skill_path),
            "inner_train_n": len(inner_train),
            "val_n": len(val_rows),
            "base_avg": base_avg,
            "mutated_avg": mut_avg,
            "accepted": error is None and mut_avg >= base_avg,
            "error": error,
            "base_eval": base_eval,
            "mutated_eval": mut_eval,
            "critique": critique,
        }
        report_path = out_dir / f"{slugify(target)}__{sid}.reflexion_report.json"
        report_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        report_rows.append(meta)
        print(f"  base={base_avg:.3f} mutated={mut_avg:.3f} accepted={meta['accepted']} error={error} -> {out_skill_path}", flush=True)

    summary = {
        "subjects": len(report_rows),
        "accepted": sum(1 for row in report_rows if row["accepted"]),
        "base_avg_mean": sum(row["base_avg"] for row in report_rows) / len(report_rows) if report_rows else None,
        "mutated_avg_mean": sum(row["mutated_avg"] for row in report_rows) / len(report_rows) if report_rows else None,
        "output_dir": str(out_dir),
    }
    (out_dir / "reflexion_optimization_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
