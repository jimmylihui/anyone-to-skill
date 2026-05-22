#!/usr/bin/env python3
"""Run an InterviewSim-style train/test evaluation on extracted Q&A data.

Methods:
  simple: personality name only, no train context.
  chronological: oldest train Q&A examples in chronological order.
  memory: retrieve top-k train Q&A by TF-IDF similarity to the test question.
  skill: use a distilled SKILL.md as the persona/context prompt.

This is a compact reproduction of InterviewSim's generation setup. It uses the
train split as context and test questions as held-out prompts, then optionally
uses an LLM judge for content similarity against the real held-out answer.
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
from typing import Iterable

from openai import OpenAI

try:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity
except Exception:
    TfidfVectorizer = None
    cosine_similarity = None


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_jsonl(path: Path, rows: Iterable[dict]) -> None:
    path.write_text("\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n", encoding="utf-8")


def extract_openrouter_keys(path: Path | None) -> list[str]:
    keys: list[str] = []
    if path and path.exists():
        keys.extend(re.findall(r"sk-or-v1-[A-Za-z0-9_-]+", path.read_text(encoding="utf-8", errors="replace")))
    if os.environ.get("OPENROUTER_API_KEYS"):
        keys.extend([k.strip() for k in re.split(r"[,\s]+", os.environ["OPENROUTER_API_KEYS"]) if k.strip()])
    if os.environ.get("OPENROUTER_API_KEY"):
        keys.append(os.environ["OPENROUTER_API_KEY"].strip())
    unique = []
    seen = set()
    for key in keys:
        if key and key not in seen:
            seen.add(key)
            unique.append(key)
    return unique


def build_clients(args) -> tuple[list[OpenAI], str]:
    if args.api == "openrouter":
        keys = extract_openrouter_keys(args.openrouter_key_file)
        if not keys:
            raise SystemExit("No OpenRouter keys found")
        print(f"[keys] loaded {len(keys)} OpenRouter keys", flush=True)
        return [OpenAI(api_key=key, base_url="https://openrouter.ai/api/v1") for key in keys], args.model
    if args.api == "openai":
        key = os.environ.get("OPENAI_API_KEY")
        if not key:
            raise SystemExit("OPENAI_API_KEY missing")
        return [OpenAI(api_key=key)], args.model
    raise SystemExit(f"Unsupported api: {args.api}")


def format_examples(examples: list[dict]) -> str:
    parts = []
    for i, ex in enumerate(examples, 1):
        parts.append(f"Example {i}\nQ: {ex['question']}\nA: {ex['answer']}")
    return "\n\n".join(parts)


def build_memory_retriever(train_rows: list[dict]):
    if TfidfVectorizer is None:
        raise SystemExit("scikit-learn is required for memory retrieval")
    docs = [row["question"] + "\n" + row["answer"] for row in train_rows]
    vectorizer = TfidfVectorizer(stop_words="english", max_features=20000, ngram_range=(1, 2))
    matrix = vectorizer.fit_transform(docs)

    def retrieve(question: str, k: int) -> list[dict]:
        qv = vectorizer.transform([question])
        scores = cosine_similarity(qv, matrix).ravel()
        idxs = scores.argsort()[::-1][:k]
        return [train_rows[int(i)] for i in idxs]

    return retrieve


def select_context(method: str, train_rows: list[dict], test_question: str, retrieve, args) -> list[dict]:
    if method in {"simple", "skill"}:
        return []
    if method == "chronological":
        return train_rows[: args.chrono_examples]
    if method in {"memory", "skill_memory"}:
        return retrieve(test_question, args.memory_k)
    raise ValueError(method)


def generate_answer(client_iter, model: str, target: str, method: str, context: list[dict], question: str, retries: int, skill_text: str = "") -> str:
    context_text = format_examples(context)
    if method == "skill":
        user = f"""Use this SKILL.md to simulate {target}.

SKILL.md:
{skill_text}

Held-out interview question:
{question}

Answer as {target} would answer in an interview. Follow the skill's mental models, voice, and boundaries. Do not mention the skill or that you are an AI."""
    elif method == "skill_memory":
        user = f"""Use this SKILL.md plus retrieved historical interview Q&A to simulate {target}.

SKILL.md:
{skill_text}

Retrieved historical examples:
{context_text}

Held-out interview question:
{question}

Answer as {target} would answer in an interview. Use the skill for mental models and voice, and the retrieved examples for grounding. Do not mention the skill, retrieval, or that you are an AI."""
    elif context_text:
        user = f"""You are simulating {target} using historical interview Q&A examples.

Historical examples:
{context_text}

Held-out interview question:
{question}

Answer as {target} would answer in an interview. Use the examples for factual grounding, worldview, and speaking style. Do not mention that you are an AI or that you saw examples."""
    else:
        user = f"""Answer the following interview question as {target} would answer it.

Question:
{question}

Do not mention that you are an AI."""

    for attempt in range(retries):
        client = next(client_iter)
        try:
            resp = client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": user}],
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


def judge_content(client_iter, model: str, question: str, real_answer: str, generated: str, retries: int) -> tuple[int | None, str]:
    prompt = f"""You are evaluating personality simulation against a held-out real interview answer.

Question:
{question}

Real held-out answer:
{real_answer}

Generated answer:
{generated}

Score content similarity from 1 to 5:
5 = highly similar meaning and key ideas
4 = mostly similar with minor omissions
3 = moderate overlap
2 = weak overlap or mostly generic
1 = contradiction or missing the real content

Return strict JSON: {{"score": 1, "reason": "short reason"}}"""
    for attempt in range(retries):
        client = next(client_iter)
        try:
            resp = client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.0,
                max_tokens=300,
            )
            raw = resp.choices[0].message.content.strip()
            raw = re.sub(r"^```(?:json)?\s*", "", raw)
            raw = re.sub(r"\s*```$", "", raw)
            data = json.loads(raw)
            return int(data.get("score")), str(data.get("reason", ""))
        except Exception as exc:
            if attempt == retries - 1:
                return None, f"judge_error: {type(exc).__name__}: {exc}"
            time.sleep(2 * (attempt + 1))
    return None, "judge_error"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--target", default="Andrej Karpathy")
    parser.add_argument("--api", choices=["openrouter", "openai"], default="openrouter")
    parser.add_argument("--model", default="openrouter/owl-alpha")
    parser.add_argument("--openrouter-key-file", type=Path, default=None)
    parser.add_argument("--methods", nargs="+", default=["simple", "chronological", "memory"])
    parser.add_argument("--limit", type=int, default=None, help="Limit number of test Q&A examples for a quick run")
    parser.add_argument("--chrono-examples", type=int, default=80)
    parser.add_argument("--memory-k", type=int, default=12)
    parser.add_argument("--judge", action="store_true")
    parser.add_argument("--skill-file", type=Path, default=None)
    parser.add_argument("--retries", type=int, default=2)
    parser.add_argument("--sleep", type=float, default=0.2)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    train_rows = sorted(read_jsonl(args.dataset / "qa_train.jsonl"), key=lambda r: (r.get("upload_date") or "", r.get("id") or ""))
    test_rows = sorted(read_jsonl(args.dataset / "qa_test.jsonl"), key=lambda r: (r.get("upload_date") or "", r.get("id") or ""))
    if args.limit:
        test_rows = test_rows[: args.limit]

    clients, model = build_clients(args)
    client_iter = cycle(clients)
    retrieve = build_memory_retriever(train_rows) if any(m in args.methods for m in ["memory", "skill_memory"]) else None
    skill_text = args.skill_file.read_text(encoding="utf-8") if args.skill_file else ""

    out_dir = args.dataset / "interviewsim_runs"
    out_dir.mkdir(exist_ok=True)
    summary = []

    for method in args.methods:
        out_path = out_dir / f"{method}_predictions.jsonl"
        existing = [] if args.overwrite or not out_path.exists() else read_jsonl(out_path)
        done_ids = {row["test_id"] for row in existing}
        rows = list(existing)
        print(f"[method] {method} existing={len(existing)} total={len(test_rows)}", flush=True)
        for i, item in enumerate(test_rows, 1):
            if item["id"] in done_ids:
                print(f"  {i}/{len(test_rows)} skip {item['id']}", flush=True)
                continue
            context = select_context(method, train_rows, item["question"], retrieve, args)
            print(f"  {i}/{len(test_rows)} generate context={len(context)} {item['id']}", flush=True)
            generated = generate_answer(client_iter, model, args.target, method, context, item["question"], args.retries, skill_text)
            rec = {
                "method": method,
                "test_id": item["id"],
                "target": args.target,
                "question": item["question"],
                "real_answer": item["answer"],
                "generated_answer": generated,
                "test_video_id": item["video_id"],
                "test_video_title": item["video_title"],
                "test_upload_date": item.get("upload_date"),
                "context_ids": [ex["id"] for ex in context],
            }
            if args.judge:
                score, reason = judge_content(client_iter, model, item["question"], item["answer"], generated, args.retries)
                rec["content_similarity_score"] = score
                rec["content_similarity_reason"] = reason
                print(f"    score={score} {reason[:80]}", flush=True)
            rows.append(rec)
            write_jsonl(out_path, rows)
            done_ids.add(item["id"])
            time.sleep(args.sleep)

        scores = [row.get("content_similarity_score") for row in rows if isinstance(row.get("content_similarity_score"), int)]
        method_summary = {
            "method": method,
            "predictions": len(rows),
            "judged": len(scores),
            "avg_content_similarity": round(statistics.mean(scores), 3) if scores else None,
            "output": str(out_path),
        }
        summary.append(method_summary)
        print(json.dumps(method_summary, ensure_ascii=False), flush=True)

    summary_path = out_dir / "summary.json"
    summary_path.write_text(json.dumps({"dataset": str(args.dataset), "model": model, "summary": summary}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[done] {summary_path}", flush=True)


if __name__ == "__main__":
    main()
