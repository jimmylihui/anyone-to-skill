#!/usr/bin/env python3
from __future__ import annotations
import argparse, json, os, re, subprocess, sys, threading, time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_interviewsim_multiperson_eval import read_jsonl, extract_openrouter_keys, format_examples, make_retrievers, select_tests

try:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity
except Exception:
    TfidfVectorizer = None
    cosine_similarity = None


def slugify(text: str) -> str:
    s = re.sub(r"[^a-zA-Z0-9]+", "-", (text or "subject").strip().lower()).strip("-")
    return s or "subject"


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
                "-H", "X-Title: anyone-to-skill-multiperson",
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
            except Exception as exc:
                last = f"{type(exc).__name__}: {exc}"
                time.sleep(1.5 * (attempt + 1))
        raise RuntimeError(last)


def format_qa(rows: list[dict], max_chars: int) -> str:
    parts = []
    for i, row in enumerate(rows, 1):
        parts.append(
            f"Example {i}\nDate: {row.get('date') or row.get('upload_date') or ''}\n"
            f"Source: {row.get('title') or row.get('video_title') or row.get('url') or ''}\n"
            f"Q: {row['question']}\nA: {row['answer']}"
        )
    text = "\n\n---\n\n".join(parts)
    if len(text) > max_chars:
        text = text[:max_chars] + "\n\n[TRUNCATED]"
    return text


def distill_prompt(target: str, rows: list[dict], max_chars: int) -> str:
    slug = slugify(target)
    qa_text = format_qa(rows, max_chars)
    return f"""You are distilling an interview-grounded SKILL.md for simulating {target}.

Important constraints:
- The Q&A below has been filtered to non-knowledge-related interview examples.
- Do not write a factual biography or knowledge base.
- Extract stable personality, communication style, mental models, epistemic habits, decision heuristics, values, uncertainty patterns, and response boundaries.
- Do not use outside knowledge.
- Keep the skill compact enough to fit inside a generation prompt.

Output exactly this format:
---
name: {slug}-nonknowledge-interview-sim
description: Use when answering as {target} based only on non-knowledge interview-derived mental models and speaking style.
---
# {target} · Non-Knowledge Interview-Grounded Skill

## Persona
- ...

## Mental Models
- **Name**: ...

## Decision Heuristics
- **Name**: ...

## Voice & Style
- ...

## Honest Boundaries
- ...

## Response Rules
- ...

Filtered non-knowledge Q&A:

{qa_text}

Now generate the SKILL.md."""


def build_skill_prompt(target: str, skill_text: str, question: str) -> str:
    return f"""Use this SKILL.md to simulate {target}.

SKILL.md:
{skill_text}

Held-out interview question:
{question}

Answer as {target} would answer in an interview. Follow the skill's mental models, voice, and boundaries. Do not mention the skill or that you are an AI."""


def build_skill_memory_prompt(target: str, skill_text: str, context: list[dict], question: str) -> str:
    return f"""Use this SKILL.md plus retrieved historical interview Q&A to simulate {target}.

SKILL.md:
{skill_text}

Retrieved historical examples:
{format_examples(context)}

Held-out interview question:
{question}

Answer as {target} would answer in an interview. Use the skill for mental models and voice, and the retrieved examples for grounding. Do not mention the skill, retrieval, or that you are an AI."""


def build_skill_memory_anchored_prompt(target: str, skill_text: str, context: list[dict], question: str) -> str:
    return f"""Simulate {target} answering a held-out interview question.

Your goal is content similarity to the real interview answer, not a broad biography or generic persona.

SKILL.md:
{skill_text}

Retrieved historical examples, ordered by relevance:
{format_examples(context)}

Held-out interview question:
{question}

Answering procedure:
1. Use the retrieved examples as answer-policy anchors. Identify the closest question type and reuse its level of specificity, emotional stance, and answer structure.
2. Use the SKILL.md only for stable values, voice, boundaries, and decision rules.
3. If the question is broad, answer with the person's recurring principle or mental model, then add one compact supporting explanation.
4. If the retrieved examples do not support a concrete fact, do not invent one.
5. Match a natural interview answer length: usually 2-5 sentences unless the examples show much shorter answers.

Write only the answer as {target}. Do not mention the skill, retrieval, examples, or that you are an AI."""


def build_skill_memory_conservative_prompt(target: str, skill_text: str, context: list[dict], question: str) -> str:
    return f"""Simulate {target} answering a held-out interview question.

Optimize for matching the real answer's likely content. Be conservative: unsupported specificity is worse than a short grounded answer.

SKILL.md:
{skill_text}

Retrieved historical examples, ordered by relevance:
{format_examples(context)}

Held-out interview question:
{question}

Private procedure:
1. Decide whether the question is broad/self-contained or context-dependent.
2. If it is broad, answer with the most relevant stable value, habit, or answer policy from the skill and retrieved examples.
3. If it is context-dependent, elliptical, or asks about a specific unnamed situation, do not invent missing facts. Give a short interview-style answer that stays within what the retrieved examples support.
4. If the question asks about politics, controversy, third parties, or an off-topic issue and the examples show boundaries, redirect or decline in that same style.
5. Prefer the closest retrieved example's stance and answer length over the general persona. Avoid generic motivational filler.

Write only the answer as {target}. Do not mention the skill, retrieval, examples, or that you are an AI."""


def build_answer_plan_prompt(target: str, skill_text: str, context: list[dict], question: str) -> str:
    return f"""Create a short answer plan for simulating {target}.

Use only the persona skill and retrieved historical interview Q&A. Do not use outside knowledge or any held-out answer.

SKILL.md:
{skill_text}

Retrieved historical examples, ordered by relevance:
{format_examples(context)}

Held-out interview question:
{question}

Return strict JSON with these keys:
{{
  "question_type": "broad|context_dependent|off_topic_or_sensitive|self_assessment|process|future|relationship|other",
  "closest_evidence": "which retrieved examples or skill rules matter most",
  "answer_stance": "the likely direct stance or theme",
  "avoid": "facts or claims to avoid inventing",
  "length": "short|medium|long"
}}"""


def build_skill_memory_planned_prompt(target: str, skill_text: str, context: list[dict], question: str, plan: str) -> str:
    return f"""Simulate {target} answering a held-out interview question.

Use the answer plan as a compact grounding guide. Prefer content similarity to a real interview answer over generic persona imitation.

Answer plan:
{plan}

SKILL.md:
{skill_text}

Retrieved historical examples:
{format_examples(context)}

Held-out interview question:
{question}

Rules:
- Follow the planned stance and closest evidence.
- If the plan says context-dependent or avoid inventing facts, keep the answer short and bounded.
- Match the natural interview answer length from the plan and examples.
- Do not mention the skill, plan, retrieval, examples, or that you are an AI.

Write only the answer as {target}."""


def build_skill_memory_exemplar_prompt(target: str, skill_text: str, context: list[dict], question: str) -> str:
    return f"""Simulate {target} answering a held-out interview question by adapting the closest historical interview examples.

The retrieved examples are more important than the abstract skill. Use the skill only to break ties and preserve stable voice.

Retrieved historical examples, ordered by relevance:
{format_examples(context)}

SKILL.md:
{skill_text}

Held-out interview question:
{question}

How to answer:
- First, silently identify the closest retrieved question-answer pair by intent, not by surface words.
- Reuse that answer's stance, specificity, length, and structure.
- If several examples agree on a recurring pattern, combine that pattern in a compact answer.
- Do not add facts, names, events, opponents, policies, technologies, or biography unless they are directly supported by retrieved examples.
- Avoid generic motivation-speech language. Prefer the concrete angle shown in the closest example.

Write only the answer as {target}. Do not mention the skill, retrieval, examples, or that you are an AI."""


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


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")


def make_question_retrievers(train_by_subject):
    if TfidfVectorizer is None:
        raise SystemExit("scikit-learn missing")
    cache = {}
    for sid, rows in train_by_subject.items():
        if len(rows) < 2:
            continue
        docs = [r["question"] for r in rows]
        vec = TfidfVectorizer(stop_words="english", max_features=12000, ngram_range=(1, 2))
        mat = vec.fit_transform(docs)
        cache[sid] = (rows, vec, mat)

    def retrieve(sid, question, k):
        if sid not in cache:
            return []
        rows, vec, mat = cache[sid]
        scores = cosine_similarity(vec.transform([question]), mat).ravel()
        idxs = scores.argsort()[::-1][:k]
        return [rows[int(i)] for i in idxs]

    return retrieve


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", type=Path, required=True)
    ap.add_argument("--train-file", default="qa_train_nonknowledge.jsonl")
    ap.add_argument("--test-file", default="qa_test_nonknowledge.jsonl")
    ap.add_argument("--model", default="openrouter/owl-alpha")
    ap.add_argument("--openrouter-key-file", type=Path, default=Path("/home/myid/jl57095/TwinMarket/openrouter_caption_with_P_wave.py"))
    ap.add_argument("--methods", nargs="+", default=["skill", "skill_memory"])
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--memory-k", type=int, default=12)
    ap.add_argument("--skill-max-input-chars", type=int, default=60000)
    ap.add_argument("--workers", type=int, default=64)
    ap.add_argument("--distill-workers", type=int, default=32)
    ap.add_argument("--judge", action="store_true")
    ap.add_argument("--retries", type=int, default=3)
    ap.add_argument("--seed", type=int, default=57095)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--retry-bad", action="store_true")
    ap.add_argument("--skip-distill", action="store_true")
    ap.add_argument("--skill-dir-name", default="nonknowledge_skills")
    ap.add_argument("--retriever-mode", choices=["qa", "question"], default="qa")
    args = ap.parse_args()

    train = read_jsonl(args.dataset / args.train_file)
    test = read_jsonl(args.dataset / args.test_file)
    train_by = defaultdict(list)
    for q in sorted(train, key=lambda r: (r.get("date", ""), r.get("id", ""))):
        train_by[q["subject_id"]].append(q)
    test_rows = select_tests(test, train_by, args.limit, args.seed)
    subject_ids = sorted({q["subject_id"] for q in test_rows})
    subjects = {}
    for row in train + test:
        sid = row.get("subject_id")
        if sid in subject_ids and sid not in subjects:
            subjects[sid] = row.get("target") or row.get("subject_slug") or sid

    keys = extract_openrouter_keys(args.openrouter_key_file)
    if not keys:
        raise SystemExit("No OpenRouter keys found")
    pool = OpenRouterPool(keys, args.model)
    print(f"[data] train={len(train)} test={len(test)} selected={len(test_rows)} subjects={len(subject_ids)}", flush=True)
    print(f"[keys] loaded={len(keys)} workers={args.workers} distill_workers={args.distill_workers}", flush=True)

    out_dir = args.dataset / "interviewsim_runs"
    out_dir.mkdir(exist_ok=True)
    skill_dir = args.dataset / args.skill_dir_name
    skill_dir.mkdir(exist_ok=True)

    def skill_path(sid: str) -> Path:
        return skill_dir / f"{slugify(subjects.get(sid, sid))}__{sid}.md"

    if not args.skip_distill:
        todo = [sid for sid in subject_ids if args.overwrite or not skill_path(sid).exists()]
        print(f"[distill] existing={len(subject_ids)-len(todo)} todo={len(todo)} dir={skill_dir}", flush=True)
        def distill_one(sid: str) -> tuple[str, int, int, str | None]:
            target = subjects.get(sid, sid)
            text = pool.call(distill_prompt(target, train_by[sid], args.skill_max_input_chars), 0.2, 4000, args.retries)
            p = skill_path(sid)
            p.write_text(text + "\n", encoding="utf-8")
            return sid, len(train_by[sid]), len(text), None
        with ThreadPoolExecutor(max_workers=args.distill_workers) as ex:
            futs = {ex.submit(distill_one, sid): sid for sid in todo}
            for n, fut in enumerate(as_completed(futs), 1):
                sid = futs[fut]
                try:
                    sid, rows, chars, _ = fut.result()
                    print(f"  distill {n}/{len(todo)} rows={rows} chars={chars} target={subjects.get(sid)}", flush=True)
                except Exception as exc:
                    print(f"  DISTILL_FAIL {n}/{len(todo)} sid={sid} target={subjects.get(sid)} {type(exc).__name__}: {exc}", flush=True)

    missing = [sid for sid in subject_ids if not skill_path(sid).exists()]
    if missing:
        raise SystemExit(f"Missing skills for {len(missing)} subjects, first={missing[:5]}")
    skill_text = {sid: skill_path(sid).read_text(encoding="utf-8", errors="replace") for sid in subject_ids}
    memory_methods = {"skill_memory", "skill_memory_anchored", "skill_memory_conservative", "skill_memory_planned", "skill_memory_exemplar"}
    if any(m in memory_methods for m in args.methods):
        retrieve = make_question_retrievers(train_by) if args.retriever_mode == "question" else make_retrievers(train_by)
    else:
        retrieve = None

    suffix = Path(args.test_file).stem.replace("qa_test", "test")
    summary = []
    for method in args.methods:
        out_path = out_dir / f"{method}_{suffix}_parallel_predictions.jsonl"
        rows = [] if args.overwrite or not out_path.exists() else read_jsonl(out_path)
        if args.retry_bad and rows:
            before = len(rows)
            rows = [r for r in rows if not r.get("error") and (not args.judge or isinstance(r.get("content_similarity_score"), int))]
            print(f"[retry-bad] {method} dropped={before-len(rows)} kept={len(rows)}", flush=True)
        done = {r["test_id"] for r in rows}
        tasks = [item for item in test_rows if item["id"] not in done]
        print(f"[method] {method} existing={len(rows)} todo={len(tasks)} total={len(test_rows)} output={out_path}", flush=True)
        lock = threading.Lock()
        completed = 0
        errors = 0

        def run_one(item: dict) -> dict:
            sid = item["subject_id"]
            target = item.get("target") or item.get("subject_slug") or subjects.get(sid, sid)
            context = [] if method == "skill" else retrieve(sid, item["question"], args.memory_k)
            if method == "skill":
                prompt = build_skill_prompt(target, skill_text[sid], item["question"])
            elif method == "skill_memory_anchored":
                prompt = build_skill_memory_anchored_prompt(target, skill_text[sid], context, item["question"])
            elif method == "skill_memory_conservative":
                prompt = build_skill_memory_conservative_prompt(target, skill_text[sid], context, item["question"])
            elif method == "skill_memory_planned":
                plan = pool.call(build_answer_plan_prompt(target, skill_text[sid], context, item["question"]), 0.0, 500, args.retries)
                prompt = build_skill_memory_planned_prompt(target, skill_text[sid], context, item["question"], plan)
            elif method == "skill_memory_exemplar":
                prompt = build_skill_memory_exemplar_prompt(target, skill_text[sid], context, item["question"])
            else:
                prompt = build_skill_memory_prompt(target, skill_text[sid], context, item["question"])
            try:
                pred = pool.call(prompt, 0.3, 900, args.retries)
                rec = {
                    "method": method, "test_id": item["id"], "subject_id": sid,
                    "subject_slug": item.get("subject_slug"), "target": target, "category": item.get("person_category"),
                    "question": item["question"], "real_answer": item["answer"], "generated_answer": pred,
                    "url": item.get("url"), "skill_path": str(skill_path(sid)), "context_ids": [c["id"] for c in context],
                }
                if args.judge:
                    score, reason = parse_score(pool.call(judge_prompt(item["question"], item["answer"], pred), 0.0, 300, args.retries))
                    rec["content_similarity_score"] = score
                    rec["content_similarity_reason"] = reason
                return rec
            except Exception as exc:
                return {
                    "method": method, "test_id": item["id"], "subject_id": sid,
                    "subject_slug": item.get("subject_slug"), "target": target, "category": item.get("person_category"),
                    "question": item["question"], "real_answer": item["answer"], "generated_answer": "",
                    "url": item.get("url"), "skill_path": str(skill_path(sid)), "context_ids": [c["id"] for c in context],
                    "error": f"{type(exc).__name__}: {exc}",
                }

        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            futs = {ex.submit(run_one, item): item for item in tasks}
            for fut in as_completed(futs):
                rec = fut.result()
                with lock:
                    rows.append(rec)
                    write_jsonl(out_path, rows)
                    completed += 1
                    if rec.get("error"):
                        errors += 1
                    print(f"  done {completed}/{len(tasks)} err={errors} target={rec.get('target')} score={rec.get('content_similarity_score')}", flush=True)
        ordered = sorted(rows, key=lambda r: next((i for i, item in enumerate(test_rows) if item["id"] == r.get("test_id")), 10**9))
        write_jsonl(out_path, ordered)
        scores = [r["content_similarity_score"] for r in ordered if isinstance(r.get("content_similarity_score"), int)]
        rec = {
            "method": method,
            "predictions": len(ordered),
            "errors": sum(1 for r in ordered if r.get("error")),
            "judged": len(scores),
            "missing_score": sum(1 for r in ordered if not isinstance(r.get("content_similarity_score"), int)),
            "avg_content_similarity": round(sum(scores) / len(scores), 3) if scores else None,
            "output": str(out_path),
        }
        summary.append(rec)
        print(json.dumps(rec, ensure_ascii=False), flush=True)
    summary_path = out_dir / "parallel_nonknowledge_skill_summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[done] wrote {summary_path}", flush=True)


if __name__ == "__main__":
    main()
