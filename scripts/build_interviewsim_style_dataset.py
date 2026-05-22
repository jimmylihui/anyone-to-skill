#!/usr/bin/env python3
"""Build an InterviewSim-style dataset index from collected personality transcripts.

Outputs subject, transcript, and Q&A JSONL files with an 80/20 temporal split,
using conservative heuristic Q&A extraction for structured interview transcripts.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Iterable

CATEGORIES = [
    "Film & Television",
    "Music",
    "Sports",
    "Business & Technology",
    "Science & Academia",
    "Media & Internet",
    "Arts & Culture",
    "Public Service & Social Influence",
]

CATEGORY_OVERRIDES = {
    # Sports
    "serena-williams-asap": "Sports",
    "roger-federer-asap": "Sports",
    "naomi-osaka-asap": "Sports",
    "tiger-woods-asap": "Sports",
    # Public service / policy
    "jerome-powell-fomc": "Public Service & Social Influence",
    "janet-yellen-fomc": "Public Service & Social Influence",
    "ben-bernanke-fomc": "Public Service & Social Influence",
    "joe-biden-app": "Public Service & Social Influence",
    "donald-trump-app": "Public Service & Social Influence",
    "barack-obama-app": "Public Service & Social Influence",
    "george-w-bush-app": "Public Service & Social Influence",
    "bill-clinton-app": "Public Service & Social Influence",
    "george-hw-bush-app": "Public Service & Social Influence",
    # Science / academia
    "noam-chomsky-web": "Science & Academia",
    "neil-degrasse-tyson-web": "Science & Academia",
    "geoffrey-hinton-web": "Science & Academia",
    "fei-fei-li-web": "Science & Academia",
    "ilya-sutskever-web": "Science & Academia",
    "yann-lecun-web": "Science & Academia",
    "andrew-ng-web": "Science & Academia",
    "yoshua-bengio-web": "Science & Academia",
    "stuart-russell-web": "Science & Academia",
    "max-tegmark-web": "Science & Academia",
    # Business / tech leaders
    "jensen-huang-web": "Business & Technology",
    "sam-altman-web": "Business & Technology",
    "elon-musk-web": "Business & Technology",
    "mark-zuckerberg-web": "Business & Technology",
    "bill-gates-web": "Business & Technology",
    "satya-nadella-web": "Business & Technology",
    "sundar-pichai-web": "Business & Technology",
    "tim-cook-web": "Business & Technology",
    "jeff-bezos-web": "Business & Technology",
    "andy-jassy-web": "Business & Technology",
    "warren-buffett-web": "Business & Technology",
    "dario-amodei-web": "Business & Technology",
    "demis-hassabis-web": "Science & Academia",
    "lisa-su-web": "Business & Technology",
    "brian-chesky-web": "Business & Technology",
    "jamie-dimon-web": "Business & Technology",
    "larry-fink-web": "Business & Technology",
    "bob-iger-web": "Film & Television",
    "mary-barra-web": "Business & Technology",
    "marc-benioff-web": "Business & Technology",
    "brian-moynihan-web": "Business & Technology",
    "david-solomon-web": "Business & Technology",
    "jane-fraser-web": "Business & Technology",
    "dara-khosrowshahi-web": "Business & Technology",
    "doug-mcmillon-web": "Business & Technology",
    "ed-bastian-web": "Business & Technology",
    "scott-kirby-web": "Business & Technology",
    "jim-farley-web": "Business & Technology",
    "kelly-ortberg-web": "Business & Technology",
    "hans-vestberg-web": "Business & Technology",
    "mike-sievert-web": "Business & Technology",
    "cristiano-amon-web": "Business & Technology",
    "arvind-krishna-web": "Business & Technology",
    "chuck-robbins-web": "Business & Technology",
    "michael-dell-web": "Business & Technology",
    "hock-tan-web": "Business & Technology",
    "sanjay-mehrotra-web": "Business & Technology",
    "ted-decker-web": "Business & Technology",
    "marvin-ellison-web": "Business & Technology",
    "chris-kempczinski-web": "Business & Technology",
    "brian-cornell-web": "Business & Technology",
    "ron-vachris-web": "Business & Technology",
}

TARGET_LABEL_OVERRIDES = {
    "serena-williams-asap": ["SERENA WILLIAMS", "Serena Williams"],
    "roger-federer-asap": ["ROGER FEDERER", "Roger Federer"],
    "naomi-osaka-asap": ["NAOMI OSAKA", "Naomi Osaka"],
    "tiger-woods-asap": ["TIGER WOODS", "Tiger Woods"],
    "barack-obama-app": ["The President", "President Obama", "Barack Obama"],
    "joe-biden-app": ["The President", "President Biden", "Joe Biden"],
    "donald-trump-app": ["The President", "President Trump", "Donald Trump"],
    "george-w-bush-app": ["The President", "President Bush", "George W. Bush"],
    "george-hw-bush-app": ["The President", "President Bush", "George Bush"],
    "bill-clinton-app": ["The President", "President Clinton", "Bill Clinton"],
    "jerome-powell-fomc": ["CHAIR POWELL", "Chair Powell", "Jerome Powell"],
    "janet-yellen-fomc": ["CHAIR YELLEN", "Chair Yellen", "Janet Yellen"],
    "ben-bernanke-fomc": ["CHAIRMAN BERNANKE", "Chairman Bernanke", "Ben Bernanke"],
}

QUESTION_START = re.compile(r"^(q\.|question\b|what\b|why\b|how\b|when\b|where\b|who\b|do\b|did\b|does\b|can\b|could\b|would\b|will\b|is\b|are\b|was\b|were\b|tell me\b)", re.I)
TIMESTAMP_LABEL_RE = re.compile(r"(?<!\w)([A-Z][A-Za-z .'-]{1,60})\s*\((?:\d{1,2}:)?\d{1,2}:\d{2}(?::\d{2})?\)")
COLON_LABEL_RE = re.compile(r"(?<!\w)([A-Z][A-Za-z .'-]{1,60}|[A-Z][A-Z .'-]{1,60}):")
DOT_LABEL_RE = re.compile(r"(?<!\w)(The President|CHAIR [A-Z]+|CHAIRMAN [A-Z]+|MR\. [A-Z]+|MS\. [A-Z]+)\.")


def norm_ws(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


def slug_to_name(slug: str) -> str:
    parts = slug.split("-")
    drop = {"web", "asap", "app", "fomc", "interviews", "nonknowledge"}
    return " ".join(p.capitalize() for p in parts if p not in drop)


def stable_id(*parts: str, length: int = 16) -> str:
    return hashlib.sha1("|".join(parts).encode("utf-8", "ignore")).hexdigest()[:length]


def parse_date(value: str | None) -> str:
    if not value:
        return ""
    value = str(value)
    digits = re.sub(r"\D", "", value)
    if len(digits) >= 8:
        return digits[:8]
    return value


def is_dataset_dir(p: Path) -> bool:
    return p.is_dir() and (p / "all_sources.jsonl").exists() and (p / "metadata.json").exists()


def read_jsonl(path: Path) -> list[dict]:
    rows = []
    if not path.exists():
        return rows
    for line in path.read_text(errors="ignore").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def row_text(row: dict) -> str:
    tf = row.get("text_file")
    if not tf:
        return ""
    p = Path(tf)
    if not p.exists():
        p = Path.cwd() / tf
    if not p.exists():
        return ""
    return p.read_text(errors="ignore")


def label_variants(slug: str, target: str) -> list[str]:
    vals = list(TARGET_LABEL_OVERRIDES.get(slug, []))
    if target:
        vals.append(target)
        stripped = re.sub(r"\b(Sir|Dame|Lord|General|Admiral|Congressman|Dr\.)\b", "", target, flags=re.I)
        stripped = re.sub(r"\b(Ph\.?D\.?|M\.?D\.?|Sc\.?D\.?|M\.?Sc\.?|USAF|USN|USA|Jr\.?|Sr\.?)\b", "", stripped, flags=re.I)
        stripped = re.sub(r"[, ]+", " ", stripped).strip()
        vals.append(stripped)
        words = stripped.split()
        if len(words) >= 2:
            vals.append(words[-1])
            vals.append(" ".join(words[:2]))
    vals.append(slug_to_name(slug))
    out, seen = [], set()
    for v in vals:
        v = norm_ws(v).strip(":.")
        if v and v.lower() not in seen:
            seen.add(v.lower())
            out.append(v)
    return out


def label_is_target(label: str, variants: list[str]) -> bool:
    ll = label.lower().strip(":. ")
    for v in variants:
        vv = v.lower().strip(":. ")
        if not vv:
            continue
        if ll == vv or vv in ll or ll in vv:
            return True
    return False


def likely_question(text: str) -> bool:
    t = norm_ws(text)
    if not t or len(t) < 8 or len(t) > 1200:
        return False
    return "?" in t or bool(QUESTION_START.search(t))


def clean_question(q: str) -> str:
    q = norm_ws(q)
    q = re.sub(r"^(Q\.|Question\.?|QUESTION\.?)[ :]*", "", q).strip()
    return q


def clean_answer(a: str) -> str:
    a = norm_ws(a)
    a = re.sub(r"\b(FastScripts Transcript by ASAP Sports|Skip Navigation|All Rights Reserved).*$", "", a, flags=re.I)
    return a.strip()


def marker_extraction(text: str, variants: list[str]) -> list[tuple[str, str, float, str]]:
    txt = norm_ws(text)
    out = []
    for label in sorted(variants, key=len, reverse=True):
        # Q. question TARGET: answer, common in ASAP transcripts.
        pat = re.compile(
            r"(?:^|\s)Q\.\s*(.*?)\s+" + re.escape(label) + r"\s*[:.]\s*(.*?)(?=\s+Q\.\s|\s+THE MODERATOR\s*[:.]|\s+FastScripts|$)",
            re.I | re.S,
        )
        for m in pat.finditer(txt):
            q, a = clean_question(m.group(1)), clean_answer(m.group(2))
            if likely_question(q) and 20 <= len(a) <= 5000:
                out.append((q, a, 0.95, "q_marker_target_label"))
        # Natural interview transcript style: question? TARGET: answer.
        pat2 = re.compile(
            r"(?:^|[.!?]\s+)([^.!?]{8,500}\?)\s+" + re.escape(label) + r"\s*[:.]\s*(.*?)(?=(?:\s+[^.!?]{8,500}\?\s+" + re.escape(label) + r"\s*[:.])|$)",
            re.I | re.S,
        )
        for m in pat2.finditer(txt):
            q, a = clean_question(m.group(1)), clean_answer(m.group(2))
            if likely_question(q) and 20 <= len(a) <= 5000:
                out.append((q, a, 0.88, "question_mark_target_label"))
    return out


def collect_label_matches(text: str) -> list[tuple[int, int, str]]:
    matches = []
    for rx in (TIMESTAMP_LABEL_RE, COLON_LABEL_RE, DOT_LABEL_RE):
        for m in rx.finditer(text):
            label = norm_ws(m.group(1))
            if len(label.split()) > 8:
                continue
            matches.append((m.start(), m.end(), label))
    matches.sort(key=lambda x: x[0])
    filtered = []
    last_end = -1
    for item in matches:
        if item[0] >= last_end:
            filtered.append(item)
            last_end = item[1]
    return filtered


def speaker_extraction(text: str, variants: list[str]) -> list[tuple[str, str, float, str]]:
    txt = text
    matches = collect_label_matches(txt)
    if len(matches) < 2:
        return []
    turns = []
    for i, (s, e, label) in enumerate(matches):
        end = matches[i + 1][0] if i + 1 < len(matches) else len(txt)
        content = norm_ws(txt[e:end])
        if content:
            turns.append({"label": label, "content": content})
    out = []
    for i, turn in enumerate(turns):
        if not label_is_target(turn["label"], variants):
            continue
        answer = clean_answer(turn["content"])
        if len(answer) < 20 or len(answer) > 6000:
            continue
        # Walk backward over short interviewer fragments until previous target answer.
        q_parts = []
        j = i - 1
        while j >= 0 and not label_is_target(turns[j]["label"], variants) and len(q_parts) < 3:
            q_parts.insert(0, turns[j]["content"])
            if likely_question(turns[j]["content"]):
                break
            j -= 1
        question = clean_question(" ".join(q_parts))
        if likely_question(question):
            out.append((question, answer, 0.82, "speaker_turn_previous_question"))
    return out


def dedupe_qas(qas: Iterable[tuple[str, str, float, str]]) -> list[tuple[str, str, float, str]]:
    seen = set()
    out = []
    for q, a, conf, method in qas:
        q, a = clean_question(q), clean_answer(a)
        key = hashlib.sha1((q[:200] + "|" + a[:300]).lower().encode("utf-8", "ignore")).hexdigest()
        if key in seen:
            continue
        seen.add(key)
        out.append((q, a, conf, method))
    return out



def alternating_qa_extraction(text: str) -> list[tuple[str, str, float, str]]:
    """Extract Q&A from interview pages that alternate question and answer paragraphs."""
    lines = [norm_ws(x) for x in text.splitlines()]
    lines = [x for x in lines if x]
    if len(lines) < 8:
        return []
    # Start near the first plausible interview question, after profile/chrome.
    start = 0
    for i, line in enumerate(lines):
        if "?" in line and 8 <= len(line) <= 300:
            start = i
            break
    lines = lines[start:]
    out = []
    current_q = None
    answer_parts = []
    for line in lines:
        low = line.lower()
        if low in {"interviews", "short profile", "name:", "dob:", "place of birth:", "occupation:"}:
            continue
        is_q = ("?" in line and 8 <= len(line) <= 450) or bool(QUESTION_START.search(line)) and len(line) <= 300
        if is_q:
            if current_q and answer_parts:
                ans = clean_answer(" ".join(answer_parts))
                if 20 <= len(ans) <= 5000:
                    out.append((clean_question(current_q), ans, 0.78, "alternating_interview_paragraphs"))
            current_q = line
            answer_parts = []
        elif current_q:
            # Drop standalone pull quotes and boilerplate-like fragments.
            if line.startswith("“") and line.endswith("”") and len(line) < 350:
                continue
            if any(x in low for x in ["listen to audio excerpt", "read interview", "the talks"]):
                continue
            answer_parts.append(line)
    if current_q and answer_parts:
        ans = clean_answer(" ".join(answer_parts))
        if 20 <= len(ans) <= 5000:
            out.append((clean_question(current_q), ans, 0.78, "alternating_interview_paragraphs"))
    return dedupe_qas(out)

def extract_qas(text: str, slug: str, target: str) -> list[tuple[str, str, float, str]]:
    variants = label_variants(slug, target)
    qas = []
    if slug.endswith("-thetalks") or slug.endswith("-achievement") or slug.endswith("-nobel-extra"):
        qas.extend(alternating_qa_extraction(text))
    qas.extend(marker_extraction(text, variants))
    qas.extend(speaker_extraction(text, variants))
    return dedupe_qas(qas)


def thematic_category(q: str, a: str) -> str:
    t = (q + " " + a[:300]).lower()
    if any(w in t for w in ["feel", "fear", "personality", "mindset", "emotion", "stress", "anxiety", "happy", "sad"]):
        return "Psychological Traits"
    if any(w in t for w in ["value", "motivat", "why do you", "why did you", "believe", "principle", "purpose", "goal"]):
        return "Motivations and Values"
    if any(w in t for w in ["identity", "family", "community", "race", "gender", "country", "born", "grew up"]):
        return "Social Identity"
    return "Identity Narrative"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets-root", default="datasets")
    ap.add_argument("--output", default="datasets/interviewsim_style")
    ap.add_argument("--min-transcripts", type=int, default=1)
    args = ap.parse_args()

    root = Path(args.datasets_root)
    outdir = Path(args.output)
    outdir.mkdir(parents=True, exist_ok=True)

    subjects, transcripts, qa_rows = [], [], []
    skipped = []
    for d in sorted(root.iterdir()):
        if d.name in {"sources", "interviewsim_style"} or not is_dataset_dir(d):
            continue
        meta = json.loads((d / "metadata.json").read_text(errors="ignore"))
        all_rows = read_jsonl(d / "all_sources.jsonl")
        train_ids = {stable_id(d.name, r.get("url", ""), r.get("title", ""), str(i)) for i, r in enumerate(read_jsonl(d / "train.jsonl"))}
        test_ids = {stable_id(d.name, r.get("url", ""), r.get("title", ""), str(i)) for i, r in enumerate(read_jsonl(d / "test.jsonl"))}
        if len(all_rows) < args.min_transcripts:
            skipped.append({"slug": d.name, "reason": "too_few_transcripts", "count": len(all_rows)})
            continue
        target = meta.get("target") or all_rows[0].get("target") or slug_to_name(d.name)
        category = CATEGORY_OVERRIDES.get(d.name) or all_rows[0].get("person_category") or meta.get("person_category") or "unknown"
        subject_id = stable_id("subject", d.name, target, length=12)
        subject_transcript_ids = []
        subject_qa_count = 0
        source_types = Counter()
        sorted_rows = sorted(enumerate(all_rows), key=lambda x: (parse_date(x[1].get("date") or x[1].get("upload_date")), x[0]))
        n = len(sorted_rows)
        test_start = max(1, int(n * 0.8)) if n > 1 else n
        for temporal_index, (orig_i, row) in enumerate(sorted_rows):
            split = "test" if temporal_index >= test_start and n > 1 else "train"
            date = parse_date(row.get("date") or row.get("upload_date"))
            source_type = row.get("source_type") or row.get("type") or "web_transcript"
            source_types[source_type] += 1
            tid = stable_id(d.name, row.get("url", ""), row.get("title", ""), str(orig_i), length=16)
            text = row_text(row)
            text_norm = norm_ws(text)
            trow = {
                "id": tid,
                "subject_id": subject_id,
                "subject_slug": d.name,
                "target": target,
                "person_category": category,
                "split": split,
                "temporal_index": temporal_index,
                "date": date,
                "title": row.get("title", ""),
                "url": row.get("url", ""),
                "source_type": source_type,
                "text_file": row.get("text_file", ""),
                "char_count": len(text_norm),
                "word_count": len(text_norm.split()),
            }
            transcripts.append(trow)
            subject_transcript_ids.append(tid)
            for qi, (q, a, conf, method) in enumerate(extract_qas(text, d.name, target)):
                qa_id = stable_id(tid, str(qi), q[:100], a[:100], length=18)
                qa_rows.append({
                    "id": qa_id,
                    "subject_id": subject_id,
                    "subject_slug": d.name,
                    "target": target,
                    "person_category": category,
                    "transcript_id": tid,
                    "split": split,
                    "date": date,
                    "title": row.get("title", ""),
                    "url": row.get("url", ""),
                    "question": q,
                    "answer": a,
                    "question_word_count": len(q.split()),
                    "answer_word_count": len(a.split()),
                    "confidence": conf,
                    "extraction_method": method,
                    "thematic_category_heuristic": thematic_category(q, a),
                })
                subject_qa_count += 1
        subjects.append({
            "id": subject_id,
            "slug": d.name,
            "target": target,
            "person_category": category,
            "transcript_count": len(subject_transcript_ids),
            "qa_count": subject_qa_count,
            "source_types": dict(source_types),
            "dataset_dir": str(d),
        })

    # Global Q&A dedupe after all extractors have run. This removes duplicate
    # hits from overlapping extraction rules and repeated source pages.
    deduped_qa_rows = []
    seen_qa_keys = set()
    for row in qa_rows:
        key = hashlib.sha1((row["subject_slug"] + "|" + row["question"][:240] + "|" + row["answer"][:400]).lower().encode("utf-8", "ignore")).hexdigest()
        if key in seen_qa_keys:
            continue
        seen_qa_keys.add(key)
        deduped_qa_rows.append(row)
    qa_rows = deduped_qa_rows
    qa_by_subject = Counter(row["subject_slug"] for row in qa_rows)
    for subject in subjects:
        subject["qa_count"] = qa_by_subject.get(subject["slug"], 0)

    def write_jsonl(path: Path, rows: Iterable[dict]) -> None:
        with path.open("w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

    write_jsonl(outdir / "subjects.jsonl", subjects)
    write_jsonl(outdir / "transcripts.jsonl", transcripts)
    write_jsonl(outdir / "qa_all.jsonl", qa_rows)
    write_jsonl(outdir / "qa_train.jsonl", (r for r in qa_rows if r["split"] == "train"))
    write_jsonl(outdir / "qa_test.jsonl", (r for r in qa_rows if r["split"] == "test"))
    write_jsonl(outdir / "skipped.jsonl", skipped)

    split_counts = Counter(t["split"] for t in transcripts)
    qa_split_counts = Counter(q["split"] for q in qa_rows)
    cat_subjects = Counter(s["person_category"] for s in subjects)
    cat_transcripts = Counter(t["person_category"] for t in transcripts)
    cat_qas = Counter(q["person_category"] for q in qa_rows)
    thematic = Counter(q["thematic_category_heuristic"] for q in qa_rows)
    methods = Counter(q["extraction_method"] for q in qa_rows)
    stats = {
        "built_at": datetime.utcnow().isoformat() + "Z",
        "construction_policy": {
            "source_selection": "collected public long-form interviews, press conferences, and interview-like transcripts",
            "split": "per-person temporal 80/20 split, oldest train and newest test",
            "categories": CATEGORIES,
            "qa_extraction": "conservative heuristic speaker/Q-marker extraction; low-structure transcripts kept in transcript index even if Q&A not extracted",
        },
        "subject_count": len(subjects),
        "transcript_count": len(transcripts),
        "train_transcript_count": split_counts.get("train", 0),
        "test_transcript_count": split_counts.get("test", 0),
        "qa_count": len(qa_rows),
        "train_qa_count": qa_split_counts.get("train", 0),
        "test_qa_count": qa_split_counts.get("test", 0),
        "avg_transcripts_per_subject": round(len(transcripts) / max(1, len(subjects)), 2),
        "avg_qa_per_subject": round(len(qa_rows) / max(1, len(subjects)), 2),
        "avg_qa_per_transcript": round(len(qa_rows) / max(1, len(transcripts)), 2),
        "avg_question_words": round(sum(q["question_word_count"] for q in qa_rows) / max(1, len(qa_rows)), 2),
        "avg_answer_words": round(sum(q["answer_word_count"] for q in qa_rows) / max(1, len(qa_rows)), 2),
        "category_subject_counts": dict(cat_subjects),
        "category_transcript_counts": dict(cat_transcripts),
        "category_qa_counts": dict(cat_qas),
        "thematic_category_heuristic_counts": dict(thematic),
        "qa_extraction_method_counts": dict(methods),
        "interviewsim_reference": {
            "subjects": 1000,
            "transcripts": 23536,
            "qa_pairs": 671424,
            "hours": 11464,
            "avg_transcripts_per_subject": 23.5,
            "avg_qa_per_subject": 671.4,
            "avg_qa_per_transcript": 28.5,
        },
        "coverage_vs_interviewsim_percent": {
            "subjects": round(100 * len(subjects) / 1000, 2),
            "transcripts": round(100 * len(transcripts) / 23536, 2),
            "qa_pairs": round(100 * len(qa_rows) / 671424, 2),
        },
    }
    (outdir / "dataset_card.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")

    md = [
        "# InterviewSim-Style Constructed Dataset",
        "",
        "This directory is a normalized InterviewSim-style construction over the collected public-personality transcript datasets.",
        "",
        "## Construction",
        "- Personality-level dataset directories are converted to `subjects.jsonl`.",
        "- Every source transcript is indexed in `transcripts.jsonl` with target, category, date, URL, source type, and split.",
        "- Train/test is a per-person temporal 80/20 split: oldest transcripts train, newest transcripts test.",
        "- Structured interview transcripts are converted into Q&A pairs in `qa_all.jsonl`; train/test Q&A files follow the transcript split.",
        "- Q&A theme labels are heuristic placeholders matching InterviewSim's four broad themes; LLM verification can replace them later.",
        "",
        "## Current Statistics",
        f"- Subjects: {stats['subject_count']}",
        f"- Transcripts: {stats['transcript_count']} ({stats['train_transcript_count']} train / {stats['test_transcript_count']} test)",
        f"- Q&A pairs: {stats['qa_count']} ({stats['train_qa_count']} train / {stats['test_qa_count']} test)",
        f"- Avg transcripts/person: {stats['avg_transcripts_per_subject']}",
        f"- Avg Q&A/person: {stats['avg_qa_per_subject']}",
        f"- Avg Q&A/transcript: {stats['avg_qa_per_transcript']}",
        "",
        "## Files",
        "- `subjects.jsonl`",
        "- `transcripts.jsonl`",
        "- `qa_all.jsonl`",
        "- `qa_train.jsonl`",
        "- `qa_test.jsonl`",
        "- `dataset_card.json`",
    ]
    (outdir / "README.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(json.dumps(stats, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
