#!/usr/bin/env python3
"""Build deterministic Reflexion addenda from validation failures.

This is a stable fallback when LLM-based skill rewriting is flaky. It uses
inner-train validation failures and judge reasons to append conservative,
question-type-specific rules to the existing policy skill.
"""

from __future__ import annotations

import argparse
import concurrent.futures as futures
import json
import re
import subprocess
import threading
import time
from collections import Counter, defaultdict
from pathlib import Path


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def slugify(text: str) -> str:
    return re.sub(r"[^a-zA-Z0-9]+", "-", (text or "subject").strip().lower()).strip("-") or "subject"


def extract_keys(path: Path) -> list[str]:
    text = path.read_text(encoding="utf-8", errors="ignore")
    keys = []
    for key in re.findall(r"sk-or-v1-[A-Za-z0-9_-]+", text):
        if key not in keys:
            keys.append(key)
    return keys


class Pool:
    def __init__(self, keys: list[str], model: str, max_time: int = 45):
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

    def call(self, prompt: str, temperature: float, max_tokens: int, retries: int) -> str:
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
                time.sleep(1 + attempt)
        raise RuntimeError(last)


def parse_score(raw: str) -> tuple[int | None, str]:
    raw = re.sub(r"^```(?:json)?\s*", "", raw.strip())
    raw = re.sub(r"\s*```$", "", raw)
    try:
        data = json.loads(raw)
        score = int(data.get("score"))
        if 1 <= score <= 5:
            return score, str(data.get("reason", ""))
    except Exception:
        pass
    m = re.search(r'"?score"?\s*[:=]\s*([1-5])', raw, re.I) or re.search(r"\b([1-5])\b", raw)
    if m:
        return int(m.group(1)), raw[:500]
    return None, "parse_error: " + raw[:300]


def split_rows(rows: list[dict], val_n: int) -> tuple[list[dict], list[dict]]:
    # deterministic: use every 4th-ish sample for validation to avoid randomness churn
    val = rows[:val_n]
    train = rows[val_n:]
    return train, val


def retrieve(train_rows: list[dict], question: str, k: int = 8) -> list[dict]:
    q = set(w.lower() for w in re.findall(r"\w+", question) if len(w) > 2)
    scored = []
    for row in train_rows:
        t = set(w.lower() for w in re.findall(r"\w+", row["question"] + " " + row["answer"]) if len(w) > 2)
        scored.append((len(q & t) / max(1, len(q)), row))
    scored.sort(key=lambda x: x[0], reverse=True)
    return [r for _, r in scored[:k]]


def fmt(rows: list[dict]) -> str:
    return "\n\n".join(f"Example {i}\nQ: {r['question']}\nA: {r['answer']}" for i, r in enumerate(rows, 1))


def answer_prompt(target: str, skill: str, ctx: list[dict], q: str) -> str:
    return f"""Use this skill and examples to simulate {target}.

SKILL:
{skill}

Examples:
{fmt(ctx)}

Question:
{q}

Answer as {target} would answer in an interview. Do not mention the skill or examples."""


def judge_prompt(q: str, real: str, pred: str) -> str:
    return f"""Evaluate content similarity from 1 to 5.

Question:
{q}

Real answer:
{real}

Generated answer:
{pred}

Return strict JSON: {{"score": 1, "reason": "short reason"}}"""


def classify_question(q: str) -> str:
    if re.search(r"\bwhy not\b|what do you mean|could you explain|explain what", q, re.I):
        return "context-dependent follow-up"
    if re.search(r"\bdo you think\b|\bwill\b|\bfuture\b|\bgoing to\b", q, re.I):
        return "opinion/future"
    if re.search(r"\bimprove|better|sharpen|work on|practice|process\b", q, re.I):
        return "process/improvement"
    if re.search(r"\bpressure|tough|difficult|hard|advers", q, re.I):
        return "pressure/adversity"
    if re.search(r"Germany|Palestinian|Gaza|President|United States|China|Grok|1995|Bollettieri|Taylor", q, re.I):
        return "specific context / possible knowledge leakage"
    return "general reflection"


def build_addendum(target: str, failures: list[dict]) -> str:
    types = Counter(classify_question(row["question"]) for row in failures)
    bullets = []
    if types["context-dependent follow-up"]:
        bullets.append("- For elliptical follow-ups such as 'Why not?' or 'Could you explain?', do not infer a new topic. Give a short bounded answer that explicitly stays within the immediate conversational context.")
    if types["opinion/future"]:
        bullets.append("- For 'do you think' or future-looking questions, answer with a cautious stance first, then one concrete recurring principle; avoid overconfident invented specifics.")
    if types["process/improvement"]:
        bullets.append("- For improvement/process questions, name the concrete area or habit only if supported by examples; otherwise answer in terms of preparation, consistency, and learning.")
    if types["pressure/adversity"]:
        bullets.append("- For pressure/adversity questions, acknowledge difficulty briefly, then shift to controllable process rather than broad motivational language.")
    if types["specific context / possible knowledge leakage"]:
        bullets.append("- For questions containing specific events, people, years, countries, technologies, or political context, avoid inventing details. Either answer narrowly from examples or state a boundary.")
    bullets.append("- Prefer the answer length and stance of the closest retrieved example over a generic persona summary.")
    bullets.append("- If the generated answer would need facts not present in the examples, keep it shorter and more conditional.")

    examples = "\n".join(
        f"- Failed type: {classify_question(row['question'])}; judge reason: {row['reason'][:180]}"
        for row in failures[:5]
    )
    return f"""

## Deterministic Reflexion Addendum

This addendum was derived from inner-training validation failures for {target}. It overrides earlier generic rules when applicable.

### Failure Patterns Observed
{examples}

### Added Response Rules
{chr(10).join(bullets)}
""".strip()


def evaluate(pool: Pool, target: str, skill: str, train_rows: list[dict], val_rows: list[dict], workers: int, retries: int) -> list[dict]:
    def one(row: dict) -> dict:
        ctx = retrieve(train_rows, row["question"], 8)
        try:
            pred = pool.call(answer_prompt(target, skill, ctx, row["question"]), 0.3, 700, retries)
            score, reason = parse_score(pool.call(judge_prompt(row["question"], row["answer"], pred), 0.0, 220, retries))
            return {"id": row["id"], "question": row["question"], "real_answer": row["answer"], "generated_answer": pred, "score": score, "reason": reason}
        except Exception as exc:  # noqa: BLE001
            return {"id": row["id"], "question": row["question"], "real_answer": row["answer"], "generated_answer": "", "score": None, "reason": f"{type(exc).__name__}: {exc}"}

    with futures.ThreadPoolExecutor(max_workers=workers) as ex:
        return list(ex.map(one, val_rows))


def mean(rows: list[dict]) -> float:
    scores = [r["score"] for r in rows if isinstance(r.get("score"), int)]
    return sum(scores) / len(scores) if scores else 0.0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", type=Path, default=Path("datasets/interviewsim_style_balanced_benchmark"))
    ap.add_argument("--train-file", default="qa_train_nonknowledge_style_clean_postmin10.jsonl")
    ap.add_argument("--skill-dir-name", default="style_clean_postmin10_policy_skills")
    ap.add_argument("--output-dir-name", default="style_clean_postmin10_policy_skills_deterministic_reflexion")
    ap.add_argument("--openrouter-key-file", type=Path, default=Path("/home/myid/jl57095/TwinMarket/openrouter_caption_with_P_wave.py"))
    ap.add_argument("--model", default="openrouter/owl-alpha")
    ap.add_argument("--subjects", type=int, default=10)
    ap.add_argument("--val-n", type=int, default=4)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--retries", type=int, default=2)
    args = ap.parse_args()

    keys = extract_keys(args.openrouter_key_file)
    pool = Pool(keys, args.model)
    rows = read_jsonl(args.dataset / args.train_file)
    by = defaultdict(list)
    names = {}
    for row in rows:
        by[row["subject_id"]].append(row)
        names.setdefault(row["subject_id"], row.get("target") or row.get("subject_slug") or row["subject_id"])
    sids = sorted([sid for sid in by if len(by[sid]) >= args.val_n + 8], key=lambda sid: -len(by[sid]))[: args.subjects]
    src_dir = args.dataset / args.skill_dir_name
    out_dir = args.dataset / args.output_dir_name
    out_dir.mkdir(parents=True, exist_ok=True)
    reports = []
    for sid in sids:
        target = names[sid]
        matches = list(src_dir.glob(f"*__{sid}.md"))
        if not matches:
            continue
        skill = matches[0].read_text(encoding="utf-8", errors="replace")
        tr, val = split_rows(by[sid], args.val_n)
        print(f"[subject] {target} train={len(tr)} val={len(val)}", flush=True)
        base_eval = evaluate(pool, target, skill, tr, val, args.workers, args.retries)
        failures = [r for r in base_eval if not isinstance(r.get("score"), int) or r["score"] <= 2]
        addendum = build_addendum(target, failures or sorted(base_eval, key=lambda r: r.get("score") or 0)[:2])
        new_skill = skill.rstrip() + "\n\n" + addendum + "\n"
        new_eval = evaluate(pool, target, new_skill, tr, val, args.workers, args.retries)
        base_avg, new_avg = mean(base_eval), mean(new_eval)
        accepted = new_avg >= base_avg
        out_skill = out_dir / matches[0].name
        out_skill.write_text((new_skill if accepted else skill).rstrip() + "\n", encoding="utf-8")
        report = {
            "subject_id": sid,
            "target": target,
            "base_avg": base_avg,
            "new_avg": new_avg,
            "accepted": accepted,
            "base_eval": base_eval,
            "new_eval": new_eval,
            "addendum": addendum,
            "output_skill": str(out_skill),
        }
        (out_dir / f"{slugify(target)}__{sid}.det_reflexion_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        reports.append(report)
        print(f"  base={base_avg:.3f} new={new_avg:.3f} accepted={accepted}", flush=True)
    summary = {
        "subjects": len(reports),
        "accepted": sum(r["accepted"] for r in reports),
        "base_avg_mean": sum(r["base_avg"] for r in reports) / len(reports) if reports else None,
        "new_avg_mean": sum(r["new_avg"] for r in reports) / len(reports) if reports else None,
        "output_dir": str(out_dir),
    }
    (out_dir / "deterministic_reflexion_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
