#!/usr/bin/env python3
from __future__ import annotations
import argparse, json, re, shutil
from collections import Counter, defaultdict
from pathlib import Path


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def words(text: str) -> list[str]:
    stop = {
        "the","and","that","this","with","you","your","for","are","was","were","have","has","had","not","but","from","they","them","what","when","where","why","how","who","would","could","should","about","there","their","been","being","into","out","our","his","her","him","she","he","it","its","in","on","of","to","a","an","is","as","at","by","or","if","we","i","me","my","so","do","did","does"
    }
    return [w.lower() for w in re.findall(r"[A-Za-z][A-Za-z']+", text) if len(w) > 3 and w.lower() not in stop]


def classify(q: str) -> str:
    ql = q.lower()
    if re.search(r"\b(do you think|will|future|going to|can they|would you)\b", ql):
        return "opinion_future"
    if re.search(r"\b(why|what makes|how come|explain|mean)\b", ql):
        return "reasoning_explanation"
    if re.search(r"\b(improve|better|work on|practice|process|prepare|learn)\b", ql):
        return "process_improvement"
    if re.search(r"\b(pressure|tough|hard|difficult|challenge|adversity|criticism)\b", ql):
        return "pressure_adversity"
    if len(q.split()) <= 8:
        return "short_followup"
    return "general_reflection"


def format_rules(title: str, bullets: list[str]) -> str:
    return "\n\n## " + title + "\n" + "\n".join(f"- {b}" for b in bullets) + "\n"


def variant_retriever_aware() -> str:
    return format_rules("Retriever-Aware Skill Optimization", [
        "Before answering, silently decide whether the retrieved Q&A contains a close match for the question type, stance, and conversational setup.",
        "If a close retrieved Q&A exists, imitate its answer length, directness, hedge level, and rhetorical shape before applying broad persona rules.",
        "If retrieved Q&A is only loosely related, use it for tone and recurring principles only; do not import unsupported facts or event details.",
        "For short or elliptical questions, answer conservatively from the nearest retrieved exchange rather than expanding into a generic biography or worldview.",
        "When retrieved evidence is thin, produce a shorter conditional answer instead of a polished comprehensive answer.",
    ])


def variant_anti_generic(rows: list[dict]) -> str:
    answers = " ".join(r.get("answer", "") for r in rows)
    lens = [len(str(r.get("answer", "")).split()) for r in rows]
    median_len = sorted(lens)[len(lens)//2] if lens else 80
    common = [w for w,_ in Counter(words(answers)).most_common(12)]
    return format_rules("Anti-Generic Skill Optimization", [
        f"Keep most answers near the subject's observed median answer length, about {median_len} words, unless retrieved examples are much longer.",
        "Avoid generic motivational, diplomatic, or consultant-like summaries unless the retrieved examples use that structure.",
        "Make one clear stance early; do not spend the first paragraph restating the question.",
        "Prefer concrete recurring language and answer moves from this subject's data over universal personality adjectives.",
        "Useful subject-specific lexical anchors from training data: " + ", ".join(common[:10]) + ". Use only when natural and supported by context.",
    ])


def variant_question_type(rows: list[dict]) -> str:
    counts = Counter(classify(r.get("question", "")) for r in rows)
    bullets = ["Choose a response policy by question type before answering; do not apply one global style to every question."]
    if counts["opinion_future"]:
        bullets.append("Opinion/future questions: give the stance first, then one reason or principle, with appropriate uncertainty.")
    if counts["reasoning_explanation"]:
        bullets.append("Reasoning/explanation questions: answer the causal question directly before adding context or values.")
    if counts["process_improvement"]:
        bullets.append("Process/improvement questions: name a concrete habit, adjustment, or preparation pattern rather than broad self-improvement language.")
    if counts["pressure_adversity"]:
        bullets.append("Pressure/adversity questions: acknowledge the pressure briefly, then describe controllable behavior or judgment.")
    if counts["short_followup"]:
        bullets.append("Short follow-ups: keep the answer short and tied to the previous context represented by retrieved examples; do not introduce a new topic.")
    bullets.append("Observed question-type mix in training: " + ", ".join(f"{k}={v}" for k,v in counts.most_common()) + ".")
    return format_rules("Question-Type Skill Optimization", bullets)


def variant_contrastive(sid: str, rows: list[dict], all_by: dict[str, list[dict]]) -> str:
    mine = Counter(words(" ".join(r.get("answer", "") for r in rows)))
    other = Counter()
    for osid, ors in all_by.items():
        if osid == sid:
            continue
        other.update(words(" ".join(r.get("answer", "") for r in ors[:20])))
    distinctive = []
    for w,c in mine.most_common(80):
        score = c / (1 + other[w])
        if c >= 2 and score >= 1.5:
            distinctive.append((w, score, c))
        if len(distinctive) >= 12:
            break
    anchors = ", ".join(w for w,_,_ in distinctive[:10]) or "none"
    return format_rules("Contrastive Skill Optimization", [
        "Emphasize what distinguishes this subject from other interview subjects in the benchmark; avoid generic category style.",
        "When the answer could fit many people, add the subject's characteristic stance, pacing, or framing from retrieved examples.",
        "Do not copy another public figure's generic register even if the topic overlaps.",
        "Candidate distinctive lexical anchors from this subject versus others: " + anchors + ". Use sparingly and only when contextually supported.",
    ])


def write_variant(src_dir: Path, out_dir: Path, by: dict[str, list[dict]], all_by: dict[str, list[dict]], mode: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    made = 0
    for p in src_dir.glob("*.md"):
        m = re.search(r"__([A-Za-z0-9]+)\.md$", p.name)
        if not m:
            continue
        sid = m.group(1)
        rows = by.get(sid, [])
        skill = p.read_text(encoding="utf-8", errors="replace").rstrip()
        parts = []
        if mode in {"retriever_aware", "combined"}:
            parts.append(variant_retriever_aware())
        if mode in {"anti_generic", "combined"}:
            parts.append(variant_anti_generic(rows))
        if mode in {"question_type", "combined"}:
            parts.append(variant_question_type(rows))
        if mode in {"contrastive", "combined"}:
            parts.append(variant_contrastive(sid, rows, all_by))
        (out_dir / p.name).write_text(skill + "\n" + "\n".join(parts).rstrip() + "\n", encoding="utf-8")
        made += 1
    print(mode, "wrote", made, "skills to", out_dir)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", type=Path, default=Path("datasets/interviewsim_style_balanced_benchmark"))
    ap.add_argument("--train-file", default="qa_train_nonknowledge_style_clean_postmin10.jsonl")
    ap.add_argument("--src-dir-name", default="style_clean_postmin10_policy_skills")
    ap.add_argument("--modes", nargs="+", default=["retriever_aware","anti_generic","question_type","contrastive","combined"])
    args = ap.parse_args()
    rows = read_jsonl(args.dataset / args.train_file)
    by = defaultdict(list)
    for r in rows:
        by[r["subject_id"]].append(r)
    src = args.dataset / args.src_dir_name
    for mode in args.modes:
        write_variant(src, args.dataset / f"style_clean_postmin10_policy_skills_{mode}", by, by, mode)

if __name__ == "__main__":
    main()
