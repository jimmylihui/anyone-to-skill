#!/usr/bin/env python3
from __future__ import annotations
import argparse, json, os, re, time
from itertools import cycle
from pathlib import Path
from openai import OpenAI

def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]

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

def format_qa(rows: list[dict], max_chars: int) -> str:
    parts = []
    for i, row in enumerate(rows, 1):
        parts.append(f"Example {i}\nDate: {row.get('upload_date', '')}\nSource: {row.get('video_title', '')}\nQ: {row['question']}\nA: {row['answer']}")
    text = '\n\n---\n\n'.join(parts)
    if len(text) > max_chars:
        text = text[:max_chars] + '\n\n[TRUNCATED]'
    return text

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--target', default='Andrej Karpathy')
    parser.add_argument('--api', choices=['openrouter', 'openai'], default='openrouter')
    parser.add_argument('--model', default='openrouter/owl-alpha')
    parser.add_argument('--openrouter-key-file', type=Path)
    parser.add_argument('--max-input-chars', type=int, default=90000)
    parser.add_argument('--retries', type=int, default=2)
    args = parser.parse_args()
    rows = read_jsonl(args.input)
    qa_text = format_qa(rows, args.max_input_chars)
    slug = args.target.lower().replace(' ', '-')
    prompt = f"""You are distilling an interview-grounded SKILL.md for simulating {args.target}.

Important constraint:
- The Q&A below has been filtered to non-knowledge-related examples.
- Do not turn it into a factual biography or technical knowledge base.
- Extract only stable personality, communication style, mental models, epistemic habits, decision heuristics, values, uncertainty patterns, and response boundaries.
- Do not use outside knowledge.
- Keep the skill compact enough to fit in a prompt.

Output exactly this format:
---
name: {slug}-nonknowledge-interview-sim
description: Use when answering as {args.target} based only on non-knowledge interview-derived mental models and speaking style.
---
# {args.target} · Non-Knowledge Interview-Grounded Skill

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
    clients, model = build_clients(args)
    client_iter = cycle(clients)
    for attempt in range(args.retries):
        try:
            client = next(client_iter)
            resp = client.chat.completions.create(model=model, messages=[{'role': 'user', 'content': prompt}], temperature=0.2, max_tokens=4000)
            text = resp.choices[0].message.content.strip()
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(text + '\n', encoding='utf-8')
            print(json.dumps({'input': str(args.input), 'output': str(args.output), 'rows': len(rows), 'chars': len(text), 'approx_tokens': round(len(text) / 4)}, ensure_ascii=False, indent=2), flush=True)
            return
        except Exception as exc:
            if attempt == args.retries - 1:
                raise
            print(f'[distill] retry {attempt + 1}: {type(exc).__name__}: {exc}', flush=True)
            time.sleep(2 * (attempt + 1))

if __name__ == '__main__':
    main()
