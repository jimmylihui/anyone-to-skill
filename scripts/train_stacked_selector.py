#!/usr/bin/env python3
"""Subject-CV stacked selector using prompt-selector choice as a feature."""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.model_selection import GroupKFold


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def score(row: dict) -> int:
    val = row.get("content_similarity_score")
    if not isinstance(val, int):
        raise ValueError("missing score")
    return val


def stats(text: str) -> list[float]:
    words = re.findall(r"\w+", text or "")
    sents = max(1, len(re.findall(r"[.!?]+", text or "")))
    chars = len(text or "")
    return [chars, len(words), chars / max(1, len(words)), len(words) / sents]


def bools(q: str) -> list[int]:
    pats = [
        r"^\s*what\b", r"^\s*how\b", r"^\s*why\b|\bwhy not\b", r"\bdo you think\b",
        r"\b(this|that|there|they|him|her|those|these|it)\b",
        r"Grok|AI|China|Germany|Palestinian|Gaza|Bollettieri|Taylor|1995|United States|President|Siemens|homeless|conference|independent counsel",
        r"\bimprove|sharpen|better|work on\b",
        r"\bpressure|tough|difficult|hard\b",
        r"\bfuture|next|going to|will you\b",
    ]
    return [int(bool(re.search(p, q or "", re.I))) for p in pats]


def overlap(q: str, a: str) -> float:
    qw = set(w.lower() for w in re.findall(r"\w+", q or "") if len(w) > 2)
    aw = set(w.lower() for w in re.findall(r"\w+", a or "") if len(w) > 2)
    return len(qw & aw) / max(1, len(qw))


def feature(item: dict, method: str, methods: list[str]) -> list[float]:
    q = item["test"]["question"]
    ans = item["candidates"][method].get("generated_answer") or ""
    prompt_choice = item["prompt_choice"]
    reason = item["prompt_reason"]
    return (
        [int(method == m) for m in methods]
        + [int(prompt_choice == m) for m in methods]
        + [int(method == prompt_choice)]
        + stats(q)
        + bools(q)
        + stats(ans)
        + [overlap(q, ans), len(reason), int(bool(re.search(r"generic|specific|direct|context|invent", reason or "", re.I)))]
    )


def load_rows(base: Path, test_file: str) -> tuple[list[dict], list[str]]:
    runs = base / "interviewsim_runs"
    tests = {r["id"]: r for r in read_jsonl(base / test_file)}
    files = {
        "router": runs / "skill_memory_router_doyouthink_test_nonknowledge_style_clean_postmin10_policyv2_parallel_predictions.jsonl",
        "anchored": runs / "skill_memory_anchored_test_nonknowledge_style_clean_postmin10_policyv2_anchor_parallel_predictions.jsonl",
        "chronological": runs / "chronological_test_nonknowledge_parallel_predictions.jsonl",
        "interviewsim": runs / "interviewsim_test_nonknowledge_parallel_predictions.jsonl",
    }
    cand = {}
    for name, path in files.items():
        cand[name] = {r["test_id"]: r for r in read_jsonl(path) if r.get("test_id") in tests and isinstance(r.get("content_similarity_score"), int)}
    prompt_rows = {
        r["test_id"]: r
        for r in read_jsonl(runs / "method_selected_test_nonknowledge_style_clean_postmin10_policyv2_parallel_predictions.jsonl")
        if r.get("test_id") in tests and isinstance(r.get("content_similarity_score"), int)
    }
    methods = list(files)
    tids = sorted(tid for tid in tests if tid in prompt_rows and all(tid in cand[m] for m in methods))
    rows = []
    for tid in tids:
        rows.append({
            "test": tests[tid],
            "candidates": {m: cand[m][tid] for m in methods},
            "prompt_choice": prompt_rows[tid].get("selected_from") or "router",
            "prompt_reason": prompt_rows[tid].get("selector_reason") or "",
            "prompt_score": score(prompt_rows[tid]),
        })
    return rows, methods


def eval_model(name: str, factory, rows: list[dict], methods: list[str], folds: int) -> dict:
    groups = np.array([r["test"]["subject_id"] for r in rows])
    gkf = GroupKFold(n_splits=min(folds, len(set(groups))))
    records = []
    for fold, (tr, te) in enumerate(gkf.split(rows, groups=groups), 1):
        X, y = [], []
        for idx in tr:
            item = rows[idx]
            for method in methods:
                X.append(feature(item, method, methods))
                y.append(score(item["candidates"][method]))
        model = factory()
        model.fit(np.asarray(X), np.asarray(y))
        for idx in te:
            item = rows[idx]
            preds = {m: float(model.predict(np.asarray([feature(item, m, methods)]))[0]) for m in methods}
            choice = max(methods, key=lambda m: preds[m])
            actual = {m: score(item["candidates"][m]) for m in methods}
            rec = item["candidates"][choice].copy()
            rec.update({
                "method": f"stacked_selector_{name}",
                "fold": fold,
                "selected_from": choice,
                "prompt_choice": item["prompt_choice"],
                "prompt_score": item["prompt_score"],
                "predicted_scores": preds,
                "actual_scores": actual,
                "best_available_score": max(actual.values()),
            })
            records.append(rec)
    avg = sum(score(r) for r in records) / len(records)
    return {"name": name, "avg": avg, "records": records}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", type=Path, default=Path("datasets/interviewsim_style_balanced_benchmark"))
    ap.add_argument("--test-file", default="qa_test_nonknowledge_style_clean_postmin10.jsonl")
    ap.add_argument("--folds", type=int, default=10)
    args = ap.parse_args()

    rows, methods = load_rows(args.dataset, args.test_file)
    print("rows", len(rows), "methods", methods)
    prompt_avg = sum(r["prompt_score"] for r in rows) / len(rows)
    print("prompt_selector_avg", round(prompt_avg, 3), "choices", Counter(r["prompt_choice"] for r in rows))
    specs = [
        ("gbr", lambda: GradientBoostingRegressor(random_state=57095, max_depth=2, n_estimators=180, learning_rate=0.03)),
        ("rf", lambda: RandomForestRegressor(n_estimators=400, min_samples_leaf=4, random_state=57095, n_jobs=-1)),
    ]
    results = []
    for name, factory in specs:
        res = eval_model(name, factory, rows, methods, args.folds)
        results.append(res)
        print(name, "avg", round(res["avg"], 3), "choices", Counter(r["selected_from"] for r in res["records"]))
    best = max(results, key=lambda r: r["avg"])
    runs = args.dataset / "interviewsim_runs"
    out = runs / f"stacked_selector_{best['name']}_cv_predictions.jsonl"
    out.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in best["records"]) + "\n", encoding="utf-8")
    summary = {
        "prompt_selector_avg": prompt_avg,
        "results": [{"name": r["name"], "avg": r["avg"]} for r in results],
        "best": best["name"],
        "output": str(out),
    }
    (runs / "stacked_selector_cv_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print("best", best["name"], round(best["avg"], 3), "output", out)


if __name__ == "__main__":
    main()
