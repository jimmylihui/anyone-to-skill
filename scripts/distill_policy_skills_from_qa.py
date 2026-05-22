#!/usr/bin/env python3
"""Distill style + answer-policy skills from style-clean QA training data."""

from __future__ import annotations

import argparse
import concurrent.futures as futures
import json
import random
import re
import subprocess
import time
from pathlib import Path


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def slugify(text: str) -> str:
    text = re.sub(r"[^a-zA-Z0-9]+", "_", text.lower()).strip("_")
    return text[:80] or "subject"


def load_openrouter_keys(path: Path) -> list[str]:
    text = path.read_text(encoding="utf-8", errors="ignore")
    keys = []
    for match in re.findall(r"sk-or-v1-[A-Za-z0-9]+", text):
        if match not in keys:
            keys.append(match)
    if not keys:
        raise RuntimeError(f"No OpenRouter keys found in {path}")
    return keys


def subject_id(row: dict) -> str:
    return str(row.get("subject_id") or row.get("person_id") or row.get("target") or row.get("subject") or "").strip()


def subject_name(row: dict) -> str:
    return str(row.get("target") or row.get("subject") or row.get("person") or subject_id(row)).strip()


def format_examples(rows: list[dict], max_examples: int, seed: int) -> str:
    rng = random.Random(seed)
    sample = rows[:]
    rng.shuffle(sample)
    sample = sample[:max_examples]
    parts = []
    for i, row in enumerate(sample, 1):
        q = str(row.get("question") or row.get("q") or "").strip()
        a = str(row.get("answer") or row.get("target_answer") or row.get("reference_answer") or row.get("a") or "").strip()
        if not q or not a:
            continue
        parts.append(f"Example {i}\nQ: {q}\nA: {a}")
    return "\n\n".join(parts)


def build_prompt(name: str, rows: list[dict], max_examples: int) -> str:
    examples = format_examples(rows, max_examples=max_examples, seed=hash(name) & 0xFFFFFFFF)
    return f"""You are distilling a reusable interview-answer skill for {name}.

The data below is already filtered to remove questions that mainly require specific external knowledge, one-off events, opponents, seasons, matches, projects, or chronological context. Your job is not to memorize facts. Your job is to extract how this person tends to answer broad, non-knowledge interview questions.

Create a compact but useful STYLE + ANSWER POLICY skill. It will be used later as the only instruction for answering new questions in this person's voice. It must improve answer content similarity, not merely sound generic.

Required sections:
1. Persona Snapshot
2. Core Values and Mental Models
3. Answer Policy by Question Type
   - pressure, adversity, or criticism
   - confidence, self-assessment, or identity
   - training, improvement, craft, or process
   - motivation, priorities, or values
   - future, uncertainty, goals, or expectations
   - relationships, respect, teamwork, family, fans, or peers
   - generic reflection questions
4. Voice and Structure
5. Boundaries: What Not To Invent
6. Response Rules

For each question type, say what the answer should emphasize, what it should avoid, and what rhetorical move often appears. Do not include isolated trivia unless it reflects a repeated stable pattern. Prefer concrete behavioral rules over adjectives.

Training QA:
{examples}

Now write the skill in Markdown. Keep it under 1200 words, dense, and operational."""


def call_openrouter(prompt: str, key: str, model: str, timeout: int, max_tokens: int) -> str:
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": "You distill concise, operational persona skills from interview QA."},
            {"role": "user", "content": prompt},
        ],
        "temperature": 0.2,
        "max_tokens": max_tokens,
    }
    proc = subprocess.run(
        [
            "curl",
            "-sS",
            "--max-time",
            str(timeout),
            "https://openrouter.ai/api/v1/chat/completions",
            "-H",
            f"Authorization: Bearer {key}",
            "-H",
            "Content-Type: application/json",
            "-d",
            json.dumps(payload),
        ],
        text=True,
        capture_output=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr.strip() or f"curl exit {proc.returncode}")
    data = json.loads(proc.stdout)
    if "error" in data:
        raise RuntimeError(str(data["error"]))
    return data["choices"][0]["message"]["content"].strip()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="datasets/interviewsim_style_balanced_benchmark")
    parser.add_argument("--train-file", default="qa_train_nonknowledge_style_clean_postmin10.jsonl")
    parser.add_argument("--test-file", default="qa_test_nonknowledge_style_clean_postmin10.jsonl")
    parser.add_argument("--output-dir", default="style_clean_postmin10_policy_skills")
    parser.add_argument("--openrouter-key-file", default="/home/myid/jl57095/TwinMarket/openrouter_caption_with_P_wave.py")
    parser.add_argument("--model", default="openrouter/owl-alpha")
    parser.add_argument("--workers", type=int, default=24)
    parser.add_argument("--max-examples", type=int, default=40)
    parser.add_argument("--max-tokens", type=int, default=2200)
    parser.add_argument("--timeout", type=int, default=180)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    dataset = Path(args.dataset)
    train_rows = read_jsonl(dataset / args.train_file)
    test_rows = read_jsonl(dataset / args.test_file)
    keys = load_openrouter_keys(Path(args.openrouter_key_file))
    out_dir = dataset / args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    test_subjects = {subject_id(row) for row in test_rows if subject_id(row)}
    grouped: dict[str, list[dict]] = {}
    names: dict[str, str] = {}
    for row in train_rows:
        sid = subject_id(row)
        if sid in test_subjects:
            grouped.setdefault(sid, []).append(row)
            names.setdefault(sid, subject_name(row))

    tasks = []
    for sid, rows in sorted(grouped.items(), key=lambda item: names.get(item[0], item[0]).lower()):
        name = names.get(sid, sid)
        out_path = out_dir / f"{slugify(name)}__{slugify(sid)}.md"
        if out_path.exists() and not args.force:
            continue
        tasks.append((sid, name, rows, out_path))

    print(f"keys={len(keys)} subjects={len(grouped)} to_generate={len(tasks)} output={out_dir}", flush=True)

    def run_one(index_task: tuple[int, tuple[str, str, list[dict], Path]]) -> tuple[str, bool, str]:
        index, (sid, name, rows, out_path) = index_task
        prompt = build_prompt(name, rows, args.max_examples)
        last_error = ""
        for attempt in range(4):
            key = keys[(index + attempt) % len(keys)]
            try:
                skill = call_openrouter(prompt, key, args.model, args.timeout, args.max_tokens)
                header = f"# Style and Answer Policy Skill: {name}\n\nSubject ID: {sid}\nTraining examples: {len(rows)}\n\n"
                out_path.write_text(header + skill + "\n", encoding="utf-8")
                return sid, True, str(out_path)
            except Exception as exc:  # noqa: BLE001
                last_error = str(exc)[:500]
                time.sleep(2 + attempt)
        return sid, False, last_error

    ok = 0
    with futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        for sid, success, message in ex.map(run_one, enumerate(tasks)):
            ok += int(success)
            status = "ok" if success else "fail"
            print(f"{status}\t{sid}\t{message}", flush=True)
    print(f"done ok={ok} failed={len(tasks)-ok}", flush=True)


if __name__ == "__main__":
    main()
