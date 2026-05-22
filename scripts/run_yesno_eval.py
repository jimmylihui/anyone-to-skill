#!/usr/bin/env python3
"""Create and run yes/no evaluation from held-out test Q&A.

1. Generate yes/no questions from qa_test.jsonl using the real held-out answer.
2. Answer each question with simple / chronological / memory / skill methods.
3. Compute accuracy against the generated gold yes/no label.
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


def generate_yesno(client_iter, model: str, test_rows: list[dict], out_path: Path, limit: int | None, retries: int) -> list[dict]:
    existing = read_jsonl(out_path) if out_path.exists() else []
    done = {row["source_test_id"] for row in existing}
    rows = list(existing)
    selected = test_rows[:limit] if limit else test_rows
    for i, item in enumerate(selected, 1):
        if item["id"] in done:
            print(f"[yesno] {i}/{len(selected)} skip", flush=True)
            continue
        prompt = f"""Create exactly one yes/no question whose answer is directly entailed by the real held-out answer.

Original interview question:
{item['question']}

Real held-out answer:
{item['answer']}

Rules:
- The yes/no question must be answerable from the real answer alone.
- Avoid vague preference questions.
- The gold label must be either yes or no.
- Prefer specific claims, not trivial wording.
- Do not use outside knowledge.

Return strict JSON:
{{"question": "...", "gold": "yes", "evidence": "short quote/paraphrase from real answer"}}"""
        for attempt in range(retries):
            try:
                client = next(client_iter)
                resp = client.chat.completions.create(
                    model=model,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0.1,
                    max_tokens=500,
                )
                data = parse_json(resp.choices[0].message.content)
                gold = str(data.get("gold", "")).strip().lower()
                if gold not in {"yes", "no"}:
                    raise ValueError(f"bad gold: {gold}")
                rec = {
                    "id": f"yn_{item['id']}",
                    "source_test_id": item["id"],
                    "source_question": item["question"],
                    "source_answer": item["answer"],
                    "yesno_question": str(data.get("question", "")).strip(),
                    "gold": gold,
                    "evidence": str(data.get("evidence", "")).strip(),
                    "video_title": item.get("video_title"),
                    "upload_date": item.get("upload_date"),
                }
                rows.append(rec)
                write_jsonl(out_path, rows)
                print(f"[yesno] {i}/{len(selected)} {gold} {rec['yesno_question'][:80]}", flush=True)
                break
            except Exception as exc:
                if attempt == retries - 1:
                    print(f"[yesno] {i}/{len(selected)} ERROR {type(exc).__name__}: {exc}", flush=True)
                else:
                    time.sleep(2 * (attempt + 1))
    return rows


def format_examples(examples: list[dict]) -> str:
    return "\n\n".join(f"Example {i}\nQ: {ex['question']}\nA: {ex['answer']}" for i, ex in enumerate(examples, 1))


def build_retriever(train_rows: list[dict]):
    docs = [row["question"] + "\n" + row["answer"] for row in train_rows]
    vec = TfidfVectorizer(stop_words="english", max_features=20000, ngram_range=(1, 2))
    mat = vec.fit_transform(docs)

    def retrieve(question: str, k: int):
        scores = cosine_similarity(vec.transform([question]), mat).ravel()
        return [train_rows[int(i)] for i in scores.argsort()[::-1][:k]]

    return retrieve


def method_context(method: str, train_rows: list[dict], question: str, retrieve, args):
    if method in {"simple", "skill"}:
        return []
    if method == "chronological":
        return train_rows[:args.chrono_examples]
    if method == "memory":
        return retrieve(question, args.memory_k)
    if method == "skill_memory":
        return retrieve(question, args.memory_k)
    raise ValueError(method)


def answer_yesno(client_iter, model: str, target: str, method: str, yn_question: str, context: list[dict], skill_text: str, retries: int) -> tuple[str | None, str]:
    context_text = format_examples(context)
    if method == "simple":
        prompt = f"""Answer this yes/no question as {target} would, using only your knowledge of {target}.

Question: {yn_question}

Return strict JSON: {{"answer": "yes", "reason": "one short sentence"}}"""
    elif method == "skill":
        prompt = f"""Use this SKILL.md to answer as {target}.

SKILL.md:
{skill_text}

Yes/no question: {yn_question}

Return strict JSON: {{"answer": "yes", "reason": "one short sentence"}}"""
    elif method == "skill_memory":
        prompt = f"""Use this SKILL.md plus retrieved historical interview Q&A to answer as {target}.

SKILL.md:
{skill_text}

Retrieved Q&A:
{context_text}

Yes/no question: {yn_question}

Return strict JSON: {{"answer": "yes", "reason": "one short sentence"}}"""
    else:
        prompt = f"""Use these historical interview Q&A examples to answer as {target}.

Historical Q&A:
{context_text}

Yes/no question: {yn_question}

Return strict JSON: {{"answer": "yes", "reason": "one short sentence"}}"""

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
            ans = str(data.get("answer", "")).strip().lower()
            if ans not in {"yes", "no"}:
                raise ValueError(f"bad answer: {ans}")
            return ans, str(data.get("reason", ""))
        except Exception as exc:
            if attempt == retries - 1:
                return None, f"error: {type(exc).__name__}: {exc}"
            time.sleep(2 * (attempt + 1))
    return None, "error"


def run_eval(args, client_iter, model: str, train_rows: list[dict], yesno_rows: list[dict]):
    out_dir = args.dataset / "yesno_runs"
    out_dir.mkdir(exist_ok=True)
    retrieve = build_retriever(train_rows) if any(m in args.methods for m in ["memory", "skill_memory"]) else None
    skill_text = args.skill_file.read_text(encoding="utf-8") if args.skill_file else ""
    summary = []
    for method in args.methods:
        out_path = out_dir / f"{method}_yesno.jsonl"
        rows = [] if args.overwrite or not out_path.exists() else read_jsonl(out_path)
        done = {row["yesno_id"] for row in rows}
        print(f"[method] {method} existing={len(rows)} total={len(yesno_rows)}", flush=True)
        for i, item in enumerate(yesno_rows, 1):
            if item["id"] in done:
                print(f"  {i}/{len(yesno_rows)} skip", flush=True)
                continue
            context = method_context(method, train_rows, item["yesno_question"], retrieve, args)
            pred, reason = answer_yesno(client_iter, model, args.target, method, item["yesno_question"], context, skill_text, args.retries)
            correct = pred == item["gold"]
            rec = {
                "method": method,
                "yesno_id": item["id"],
                "question": item["yesno_question"],
                "gold": item["gold"],
                "prediction": pred,
                "correct": correct,
                "reason": reason,
                "context_ids": [r["id"] for r in context],
                "source_test_id": item["source_test_id"],
            }
            rows.append(rec)
            write_jsonl(out_path, rows)
            print(f"  {i}/{len(yesno_rows)} pred={pred} gold={item['gold']} correct={correct}", flush=True)
            time.sleep(args.sleep)
        valid = [r for r in rows if r.get("prediction") in {"yes", "no"}]
        acc = sum(1 for r in valid if r.get("correct")) / len(valid) if valid else None
        summary.append({"method": method, "n": len(valid), "accuracy": round(acc, 4) if acc is not None else None, "output": str(out_path)})
    (out_dir / "summary.json").write_text(json.dumps({"model": model, "summary": summary}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"summary": summary}, ensure_ascii=False, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--target", default="Andrej Karpathy")
    parser.add_argument("--api", choices=["openrouter", "openai"], default="openrouter")
    parser.add_argument("--model", default="openrouter/owl-alpha")
    parser.add_argument("--openrouter-key-file", type=Path)
    parser.add_argument("--skill-file", type=Path)
    parser.add_argument("--methods", nargs="+", default=["simple", "chronological", "memory", "skill", "skill_memory"])
    parser.add_argument("--limit", type=int, default=20)
    parser.add_argument("--chrono-examples", type=int, default=80)
    parser.add_argument("--memory-k", type=int, default=12)
    parser.add_argument("--retries", type=int, default=2)
    parser.add_argument("--sleep", type=float, default=0.2)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--overwrite-questions", action="store_true")
    args = parser.parse_args()

    clients, model = build_clients(args)
    client_iter = cycle(clients)
    train_rows = sorted(read_jsonl(args.dataset / "qa_train.jsonl"), key=lambda r: (r.get("upload_date") or "", r.get("id") or ""))
    test_rows = sorted(read_jsonl(args.dataset / "qa_test.jsonl"), key=lambda r: (r.get("upload_date") or "", r.get("id") or ""))
    out_dir = args.dataset / "yesno_runs"
    out_dir.mkdir(exist_ok=True)
    yn_path = out_dir / "yesno_questions.jsonl"
    if args.overwrite_questions and yn_path.exists():
        yn_path.unlink()
    yesno_rows = generate_yesno(client_iter, model, test_rows, yn_path, args.limit, args.retries)
    if args.limit:
        yesno_rows = yesno_rows[: args.limit]
    run_eval(args, client_iter, model, train_rows, yesno_rows)


if __name__ == "__main__":
    main()
