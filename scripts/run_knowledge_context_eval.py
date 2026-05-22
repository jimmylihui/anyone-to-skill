#!/usr/bin/env python3
"""Oracle-knowledge controlled InterviewSim-style evaluation.

For each held-out test Q&A, extract neutral, style-stripped knowledge from the
real answer. Then provide that knowledge as extra context to each method before
it generates an answer. This intentionally uses test-answer-derived knowledge to
measure how methods perform when the knowledge gap is reduced.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import statistics
import time
from itertools import cycle
from pathlib import Path

from openai import OpenAI
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + ("\n" if rows else ""), encoding="utf-8")


def extract_openrouter_keys(path: Path | None) -> list[str]:
    keys = []
    if path and path.exists():
        keys.extend(re.findall(r"sk-or-v1-[A-Za-z0-9_-]+", path.read_text(encoding="utf-8", errors="replace")))
    if os.environ.get("OPENROUTER_API_KEYS"):
        keys.extend(k.strip() for k in re.split(r"[,\s]+", os.environ["OPENROUTER_API_KEYS"]) if k.strip())
    if os.environ.get("OPENROUTER_API_KEY"):
        keys.append(os.environ["OPENROUTER_API_KEY"].strip())
    out, seen = [], set()
    for key in keys:
        if key and key not in seen:
            seen.add(key)
            out.append(key)
    return out


def build_clients(args):
    if args.api == "openrouter":
        keys = extract_openrouter_keys(args.openrouter_key_file)
        if not keys:
            raise SystemExit("No OpenRouter keys found")
        print(f"[keys] loaded {len(keys)} OpenRouter keys", flush=True)
        return [OpenAI(api_key=k, base_url="https://openrouter.ai/api/v1") for k in keys], args.model
    key = os.environ.get("OPENAI_API_KEY")
    if not key:
        raise SystemExit("OPENAI_API_KEY missing")
    return [OpenAI(api_key=key)], args.model


def parse_json(raw: str) -> dict:
    raw = raw.strip()
    raw = re.sub(r"^```(?:json)?\s*", "", raw)
    raw = re.sub(r"\s*```$", "", raw)
    return json.loads(raw)


def generate_knowledge(client_iter, model: str, test_rows: list[dict], out_path: Path, limit: int | None, retries: int) -> list[dict]:
    existing = read_jsonl(out_path) if out_path.exists() else []
    done = {row["test_id"] for row in existing}
    rows = list(existing)
    selected = test_rows[:limit] if limit else test_rows
    for i, item in enumerate(selected, 1):
        if item["id"] in done:
            print(f"[knowledge] {i}/{len(selected)} skip", flush=True)
            continue
        prompt = f"""Extract neutral factual knowledge from this held-out interview answer.

Original question:
{item['question']}

Real answer:
{item['answer']}

Task:
- Remove personal style, rhetoric, filler, jokes, and wording quirks.
- Preserve only the concrete claims, examples, causal points, chronology, and technical details needed to answer the question.
- Do not add outside knowledge.
- Write compact neutral bullet points.

Return strict JSON:
{{"knowledge": ["fact 1", "fact 2"], "style_removed": "brief note"}}"""
        for attempt in range(retries):
            try:
                client = next(client_iter)
                resp = client.chat.completions.create(
                    model=model,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0.0,
                    max_tokens=700,
                )
                data = parse_json(resp.choices[0].message.content)
                knowledge = [str(x).strip() for x in data.get("knowledge", []) if str(x).strip()]
                rec = {
                    "test_id": item["id"],
                    "question": item["question"],
                    "real_answer": item["answer"],
                    "knowledge": knowledge,
                    "style_removed": str(data.get("style_removed", "")).strip(),
                }
                rows.append(rec)
                write_jsonl(out_path, rows)
                print(f"[knowledge] {i}/{len(selected)} facts={len(knowledge)}", flush=True)
                break
            except Exception as exc:
                if attempt == retries - 1:
                    print(f"[knowledge] {i}/{len(selected)} ERROR {type(exc).__name__}: {exc}", flush=True)
                else:
                    time.sleep(2 * (attempt + 1))
    return rows[:limit] if limit else rows


def format_examples(examples: list[dict]) -> str:
    return "\n\n".join(f"Example {i}\nQ: {ex['question']}\nA: {ex['answer']}" for i, ex in enumerate(examples, 1))


def build_retriever(train_rows: list[dict]):
    docs = [row["question"] + "\n" + row["answer"] for row in train_rows]
    vec = TfidfVectorizer(stop_words="english", max_features=20000, ngram_range=(1, 2))
    mat = vec.fit_transform(docs)

    def retrieve(question: str, k: int) -> list[dict]:
        scores = cosine_similarity(vec.transform([question]), mat).ravel()
        return [train_rows[int(i)] for i in scores.argsort()[::-1][:k]]

    return retrieve


def context_for(method: str, train_rows: list[dict], question: str, retrieve, args) -> list[dict]:
    if method in {"simple_k", "skill_k"}:
        return []
    if method == "chronological_k":
        return train_rows[: args.chrono_examples]
    if method in {"memory_k", "skill_memory_k"}:
        return retrieve(question, args.memory_k)
    raise ValueError(method)


def generate_answer(client_iter, model: str, target: str, method: str, question: str, knowledge: list[str], examples: list[dict], skill_text: str, retries: int) -> str:
    ktext = "\n".join(f"- {x}" for x in knowledge)
    etext = format_examples(examples)
    base = f"""Held-out question:
{question}

Neutral knowledge extracted from the real held-out answer. Use this as factual content, but do not copy its wording mechanically:
{ktext}
"""
    if method == "simple_k":
        prompt = f"""Answer as {target} would answer in an interview.

{base}

Use the neutral knowledge for factual content and express it naturally as {target}. Do not mention the knowledge extraction or that you are an AI."""
    elif method == "skill_k":
        prompt = f"""Use this SKILL.md to simulate {target}.

SKILL.md:
{skill_text}

{base}

Use the neutral knowledge for factual content and the skill for voice/mental models. Do not mention the skill or knowledge extraction."""
    elif method == "skill_memory_k":
        prompt = f"""Use this SKILL.md plus historical examples to simulate {target}.

SKILL.md:
{skill_text}

Historical examples:
{etext}

{base}

Use the neutral knowledge for factual content, examples for grounding, and the skill for voice/mental models. Do not mention the skill, examples, or knowledge extraction."""
    else:
        prompt = f"""Use these historical examples to simulate {target}.

Historical examples:
{etext}

{base}

Use the neutral knowledge for factual content and examples for style/grounding. Do not mention the examples or knowledge extraction."""
    for attempt in range(retries):
        try:
            client = next(client_iter)
            resp = client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.3,
                max_tokens=900,
            )
            return resp.choices[0].message.content.strip()
        except Exception as exc:
            if attempt == retries - 1:
                raise
            print(f"    retry generation {attempt + 1}: {type(exc).__name__}: {exc}", flush=True)
            time.sleep(2 * (attempt + 1))
    return ""


def judge(client_iter, model: str, question: str, real_answer: str, generated: str, retries: int):
    prompt = f"""Evaluate content similarity against a real held-out interview answer.

Question:
{question}

Real answer:
{real_answer}

Generated answer:
{generated}

Score 1-5:
5 = highly similar meaning and key ideas
4 = mostly similar with minor omissions
3 = moderate overlap
2 = weak overlap or generic
1 = contradiction or missing real content

Return strict JSON: {{"score": 1, "reason": "short reason"}}"""
    for attempt in range(retries):
        try:
            client = next(client_iter)
            resp = client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.0,
                max_tokens=300,
            )
            data = parse_json(resp.choices[0].message.content)
            return int(data.get("score")), str(data.get("reason", ""))
        except Exception as exc:
            if attempt == retries - 1:
                return None, f"judge_error: {type(exc).__name__}: {exc}"
            time.sleep(2 * (attempt + 1))
    return None, "judge_error"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--target", default="Andrej Karpathy")
    parser.add_argument("--api", choices=["openrouter", "openai"], default="openrouter")
    parser.add_argument("--model", default="openrouter/owl-alpha")
    parser.add_argument("--openrouter-key-file", type=Path)
    parser.add_argument("--skill-file", type=Path)
    parser.add_argument("--methods", nargs="+", default=["simple_k", "chronological_k", "memory_k", "skill_k", "skill_memory_k"])
    parser.add_argument("--limit", type=int, default=5)
    parser.add_argument("--chrono-examples", type=int, default=80)
    parser.add_argument("--memory-k", type=int, default=12)
    parser.add_argument("--retries", type=int, default=2)
    parser.add_argument("--sleep", type=float, default=0.2)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--overwrite-knowledge", action="store_true")
    args = parser.parse_args()

    clients, model = build_clients(args)
    client_iter = cycle(clients)
    train_rows = sorted(read_jsonl(args.dataset / "qa_train.jsonl"), key=lambda r: (r.get("upload_date") or "", r.get("id") or ""))
    test_rows = sorted(read_jsonl(args.dataset / "qa_test.jsonl"), key=lambda r: (r.get("upload_date") or "", r.get("id") or ""))
    out_dir = args.dataset / "knowledge_context_runs"
    out_dir.mkdir(exist_ok=True)
    knowledge_path = out_dir / "test_neutral_knowledge.jsonl"
    if args.overwrite_knowledge and knowledge_path.exists():
        knowledge_path.unlink()
    knowledge_rows = generate_knowledge(client_iter, model, test_rows, knowledge_path, args.limit, args.retries)
    knowledge_by_id = {row["test_id"]: row for row in knowledge_rows}
    selected_tests = (test_rows[: args.limit] if args.limit else test_rows)
    retrieve = build_retriever(train_rows) if any(m in args.methods for m in ["memory_k", "skill_memory_k"]) else None
    skill_text = args.skill_file.read_text(encoding="utf-8") if args.skill_file else ""
    summary = []
    for method in args.methods:
        out_path = out_dir / f"{method}_predictions.jsonl"
        rows = [] if args.overwrite or not out_path.exists() else read_jsonl(out_path)
        done = {r["test_id"] for r in rows}
        print(f"[method] {method} existing={len(rows)} total={len(selected_tests)}", flush=True)
        for i, item in enumerate(selected_tests, 1):
            if item["id"] in done:
                print(f"  {i}/{len(selected_tests)} skip", flush=True)
                continue
            krow = knowledge_by_id[item["id"]]
            examples = context_for(method, train_rows, item["question"], retrieve, args)
            print(f"  {i}/{len(selected_tests)} generate examples={len(examples)} facts={len(krow['knowledge'])}", flush=True)
            generated = generate_answer(client_iter, model, args.target, method, item["question"], krow["knowledge"], examples, skill_text, args.retries)
            score, reason = judge(client_iter, model, item["question"], item["answer"], generated, args.retries)
            rec = {
                "method": method,
                "test_id": item["id"],
                "question": item["question"],
                "real_answer": item["answer"],
                "neutral_knowledge": krow["knowledge"],
                "generated_answer": generated,
                "content_similarity_score": score,
                "content_similarity_reason": reason,
                "context_ids": [ex["id"] for ex in examples],
            }
            rows.append(rec)
            write_jsonl(out_path, rows)
            print(f"    score={score} {reason[:80]}", flush=True)
            time.sleep(args.sleep)
        scores = [r.get("content_similarity_score") for r in rows if isinstance(r.get("content_similarity_score"), int)]
        summary.append({"method": method, "predictions": len(rows), "judged": len(scores), "avg_content_similarity": round(statistics.mean(scores), 3) if scores else None, "output": str(out_path)})
    report = {"model": model, "limit": args.limit, "note": "Uses oracle neutral knowledge extracted from held-out answers.", "summary": summary}
    (out_dir / "summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
