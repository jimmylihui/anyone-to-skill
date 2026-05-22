#!/usr/bin/env python3
from __future__ import annotations
import argparse, json, os, re, time
from itertools import cycle
from pathlib import Path
from openai import OpenAI

def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]

def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text('\n'.join(json.dumps(row, ensure_ascii=False) for row in rows) + ('\n' if rows else ''), encoding='utf-8')

def extract_openrouter_keys(path: Path | None) -> list[str]:
    keys = []
    if path and path.exists():
        keys.extend(re.findall(r'sk-or-v1-[A-Za-z0-9_-]+', path.read_text(encoding='utf-8', errors='replace')))
    if os.environ.get('OPENROUTER_API_KEYS'):
        keys.extend(k.strip() for k in re.split(r'[,\s]+', os.environ['OPENROUTER_API_KEYS']) if k.strip())
    if os.environ.get('OPENROUTER_API_KEY'):
        keys.append(os.environ['OPENROUTER_API_KEY'].strip())
    out, seen = [], set()
    for key in keys:
        if key and key not in seen:
            seen.add(key); out.append(key)
    return out

def build_clients(args):
    if args.api == 'openrouter':
        keys = extract_openrouter_keys(args.openrouter_key_file)
        if not keys:
            raise SystemExit('No OpenRouter keys found')
        print(f'[keys] loaded {len(keys)} OpenRouter keys', flush=True)
        return [OpenAI(api_key=k, base_url='https://openrouter.ai/api/v1') for k in keys], args.model
    key = os.environ.get('OPENAI_API_KEY')
    if not key:
        raise SystemExit('OPENAI_API_KEY missing')
    return [OpenAI(api_key=key)], args.model

def parse_json(raw: str) -> dict:
    raw = raw.strip()
    raw = re.sub(r'^```(?:json)?\s*', '', raw)
    raw = re.sub(r'\s*```$', '', raw)
    return json.loads(raw)

def classify(client_iter, model: str, row: dict, retries: int) -> dict:
    prompt = f"""Classify whether this interview Q&A is primarily knowledge-related or non-knowledge-related.

Question:
{row['question']}

Answer:
{row['answer']}

Definitions:
- knowledge_related: the answer mainly depends on factual, technical, biographical, chronological, institutional, product, research, or event-specific knowledge.
- non_knowledge_related: the answer mainly reveals personality, communication style, mental models, values, epistemic habits, taste, uncertainty handling, learning style, decision heuristics, or general worldview. It can mention examples, but the core value is style/mental-model rather than factual recall.

Return strict JSON:
{{"label": "non_knowledge_related", "confidence": 0.0, "reason": "short reason"}}"""
    for attempt in range(retries):
        try:
            client = next(client_iter)
            resp = client.chat.completions.create(model=model, messages=[{'role': 'user', 'content': prompt}], temperature=0.0, max_tokens=300)
            data = parse_json(resp.choices[0].message.content)
            label = str(data.get('label', '')).strip()
            if label not in {'knowledge_related', 'non_knowledge_related'}:
                raise ValueError(f'bad label: {label}')
            return {**row, 'knowledge_label': label, 'knowledge_confidence': float(data.get('confidence', 0.0)), 'knowledge_reason': str(data.get('reason', '')).strip()}
        except Exception as exc:
            if attempt == retries - 1:
                print(f"[classify] ERROR {row.get('id')} {type(exc).__name__}: {exc}", flush=True)
                return {**row, 'knowledge_label': 'classification_error', 'knowledge_confidence': 0.0, 'knowledge_reason': f'{type(exc).__name__}: {exc}'}
            time.sleep(2 * (attempt + 1))
    return row

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--nonknowledge-output', type=Path, required=True)
    parser.add_argument('--knowledge-output', type=Path)
    parser.add_argument('--api', choices=['openrouter', 'openai'], default='openrouter')
    parser.add_argument('--model', default='openrouter/owl-alpha')
    parser.add_argument('--openrouter-key-file', type=Path)
    parser.add_argument('--retries', type=int, default=2)
    parser.add_argument('--sleep', type=float, default=0.1)
    parser.add_argument('--overwrite', action='store_true')
    args = parser.parse_args()
    rows = read_jsonl(args.input)
    existing = [] if args.overwrite or not args.output.exists() else read_jsonl(args.output)
    done = {row.get('id') for row in existing}
    out = list(existing)
    clients, model = build_clients(args)
    client_iter = cycle(clients)
    for i, row in enumerate(rows, 1):
        if row.get('id') in done:
            print(f"[classify] {i}/{len(rows)} skip {row.get('id')}", flush=True); continue
        rec = classify(client_iter, model, row, args.retries)
        out.append(rec); write_jsonl(args.output, out)
        print(f"[classify] {i}/{len(rows)} {rec.get('knowledge_label')} {row.get('id')}", flush=True)
        time.sleep(args.sleep)
    nonk = [r for r in out if r.get('knowledge_label') == 'non_knowledge_related']
    know = [r for r in out if r.get('knowledge_label') == 'knowledge_related']
    write_jsonl(args.nonknowledge_output, nonk)
    if args.knowledge_output:
        write_jsonl(args.knowledge_output, know)
    print(json.dumps({'input': str(args.input), 'output': str(args.output), 'total': len(out), 'non_knowledge_related': len(nonk), 'knowledge_related': len(know), 'classification_error': sum(1 for r in out if r.get('knowledge_label') == 'classification_error')}, ensure_ascii=False, indent=2), flush=True)

if __name__ == '__main__':
    main()
