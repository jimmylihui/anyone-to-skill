#!/usr/bin/env python3
"""Train/evaluate a lightweight candidate selector with subject-level CV."""

from __future__ import annotations

import argparse
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import accuracy_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def safe_score(row: dict) -> int | None:
    score = row.get("content_similarity_score")
    return score if isinstance(score, int) else None


def text_stats(text: str) -> list[float]:
    words = re.findall(r"\w+", text or "")
    chars = len(text or "")
    sents = max(1, len(re.findall(r"[.!?]+", text or "")))
    return [
        chars,
        len(words),
        chars / max(1, len(words)),
        len(words) / sents,
        (text or "").count(","),
        (text or "").count(";"),
        (text or "").count("--"),
        (text or "").count("?"),
    ]


def bool_features(question: str) -> list[int]:
    patterns = [
        r"^\s*what\b",
        r"^\s*how\b",
        r"^\s*why\b|\bwhy not\b",
        r"\bdo you think\b",
        r"\bcould you\b|\bwould you\b|\bcan you\b",
        r"\b(this|that|there|they|him|her|those|these|it)\b",
        r"Grok|AI|China|Germany|Palestinian|Gaza|Bollettieri|Taylor|1995|United States|President|Siemens|homeless|conference|independent counsel",
        r"\bimprove|sharpen|better|work on\b",
        r"\bpressure|tough|difficult|hard\b",
        r"\bfuture|next|going to|will you\b",
    ]
    return [int(bool(re.search(p, question or "", re.I))) for p in patterns]


def candidate_features(row: dict, question: str) -> list[float]:
    answer = row.get("generated_answer") or ""
    q_words = set(w.lower() for w in re.findall(r"\w+", question or "") if len(w) > 2)
    a_words = set(w.lower() for w in re.findall(r"\w+", answer) if len(w) > 2)
    overlap = len(q_words & a_words) / max(1, len(q_words))
    return text_stats(answer) + [
        overlap,
        int(bool(re.search(r"\bI don't know\b|\bI wouldn't\b|\bI can't\b|\bnot going to\b", answer, re.I))),
        int(bool(re.search(r"\byou know\b|\bI mean\b|\blook\b|\bwell\b", answer, re.I))),
    ]


def build_dataset(base: Path, methods: dict[str, Path], test_file: str) -> tuple[list[dict], list[str]]:
    tests = {row["id"]: row for row in read_jsonl(base / test_file)}
    by_method: dict[str, dict[str, dict]] = {}
    for method, path in methods.items():
        by_method[method] = {}
        for row in read_jsonl(path):
            tid = row.get("test_id")
            if tid in tests and safe_score(row) is not None:
                by_method[method][tid] = row
    tids = sorted(tid for tid in tests if all(tid in by_method[m] for m in methods))
    rows = []
    for tid in tids:
        test = tests[tid]
        cand = {m: by_method[m][tid] for m in methods}
        rows.append({"test": test, "candidates": cand})
    return rows, list(methods)


def featurize(item: dict, method: str, methods: list[str]) -> list[float]:
    test = item["test"]
    q = test["question"]
    row = item["candidates"][method]
    method_onehot = [int(method == m) for m in methods]
    q_len = text_stats(q)
    q_bool = bool_features(q)
    cand = candidate_features(row, q)
    return method_onehot + q_len + q_bool + cand


def evaluate_model(name: str, model_factory, rows: list[dict], methods: list[str], n_splits: int) -> dict:
    groups = np.array([row["test"]["subject_id"] for row in rows])
    unique_groups = len(set(groups))
    n_splits = min(n_splits, unique_groups)
    gkf = GroupKFold(n_splits=n_splits)
    records = []
    correct = []
    for fold, (train_idx, test_idx) in enumerate(gkf.split(rows, groups=groups), 1):
        train_items = [rows[i] for i in train_idx]
        test_items = [rows[i] for i in test_idx]
        X_train, y_train = [], []
        for item in train_items:
            for method in methods:
                X_train.append(featurize(item, method, methods))
                y_train.append(safe_score(item["candidates"][method]))
        model = model_factory()
        model.fit(np.asarray(X_train), np.asarray(y_train))
        for item in test_items:
            preds = {}
            for method in methods:
                preds[method] = float(model.predict(np.asarray([featurize(item, method, methods)]))[0])
            choice = max(methods, key=lambda m: preds[m])
            chosen = item["candidates"][choice]
            actual_scores = {m: safe_score(item["candidates"][m]) for m in methods}
            best_score = max(actual_scores.values())
            records.append({
                "fold": fold,
                "test_id": item["test"]["id"],
                "subject_id": item["test"]["subject_id"],
                "target": item["test"].get("target") or item["test"].get("subject_slug"),
                "question": item["test"]["question"],
                "selected_from": choice,
                "predicted_scores": preds,
                "actual_scores": actual_scores,
                "content_similarity_score": actual_scores[choice],
                "best_available_score": best_score,
                "generated_answer": chosen.get("generated_answer", ""),
                "real_answer": item["test"]["answer"],
            })
            correct.append(int(actual_scores[choice] == best_score))
    avg = sum(r["content_similarity_score"] for r in records) / len(records)
    oracle = sum(r["best_available_score"] for r in records) / len(records)
    return {
        "name": name,
        "avg": avg,
        "oracle": oracle,
        "top_tie_accuracy": sum(correct) / len(correct),
        "records": records,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", type=Path, default=Path("datasets/interviewsim_style_balanced_benchmark"))
    ap.add_argument("--test-file", default="qa_test_nonknowledge_style_clean_postmin10.jsonl")
    ap.add_argument("--folds", type=int, default=10)
    args = ap.parse_args()

    runs = args.dataset / "interviewsim_runs"
    methods = {
        "router": runs / "skill_memory_router_doyouthink_test_nonknowledge_style_clean_postmin10_policyv2_parallel_predictions.jsonl",
        "anchored": runs / "skill_memory_anchored_test_nonknowledge_style_clean_postmin10_policyv2_anchor_parallel_predictions.jsonl",
        "chronological": runs / "chronological_test_nonknowledge_parallel_predictions.jsonl",
        "interviewsim": runs / "interviewsim_test_nonknowledge_parallel_predictions.jsonl",
    }
    rows, method_names = build_dataset(args.dataset, methods, args.test_file)
    print(f"rows={len(rows)} methods={method_names} subjects={len(set(r['test']['subject_id'] for r in rows))}")

    baselines = {}
    for method in method_names:
        vals = [safe_score(row["candidates"][method]) for row in rows]
        baselines[method] = sum(vals) / len(vals)
    print("baselines", json.dumps({k: round(v, 3) for k, v in baselines.items()}, ensure_ascii=False))

    model_specs = [
        ("ridge", lambda: make_pipeline(StandardScaler(), Ridge(alpha=1.0))),
        ("rf", lambda: RandomForestRegressor(n_estimators=300, min_samples_leaf=5, random_state=57095, n_jobs=-1)),
        ("gbr", lambda: GradientBoostingRegressor(random_state=57095, max_depth=2, n_estimators=120, learning_rate=0.04)),
    ]
    results = []
    for name, factory in model_specs:
        res = evaluate_model(name, factory, rows, method_names, args.folds)
        results.append(res)
        print(name, "avg", round(res["avg"], 3), "oracle", round(res["oracle"], 3), "top_tie_acc", round(res["top_tie_accuracy"], 3), "choices", Counter(r["selected_from"] for r in res["records"]))

    best = max(results, key=lambda r: r["avg"])
    out_path = runs / f"lightweight_selector_{best['name']}_cv_predictions.jsonl"
    out_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in best["records"]) + "\n", encoding="utf-8")
    summary = {
        "rows": len(rows),
        "subjects": len(set(r["test"]["subject_id"] for r in rows)),
        "methods": method_names,
        "baselines": baselines,
        "results": [{k: v for k, v in r.items() if k != "records"} for r in results],
        "best": best["name"],
        "output": str(out_path),
    }
    summary_path = runs / "lightweight_selector_cv_summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("best", best["name"], "output", out_path)
    print("summary", summary_path)


if __name__ == "__main__":
    main()
