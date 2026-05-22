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
    keys=[]
    if path and path.exists(): keys.extend(re.findall(r'sk-or-v1-[A-Za-z0-9_-]+', path.read_text(encoding='utf-8', errors='replace')))
    if os.environ.get('OPENROUTER_API_KEYS'): keys.extend(k.strip() for k in re.split(r'[,\s]+', os.environ['OPENROUTER_API_KEYS']) if k.strip())
    if os.environ.get('OPENROUTER_API_KEY'): keys.append(os.environ['OPENROUTER_API_KEY'].strip())
    out=[]; seen=set()
    for k in keys:
        if k and k not in seen: seen.add(k); out.append(k)
    return out

def build_clients(args):
    if args.api == 'openrouter':
        keys=extract_openrouter_keys(args.openrouter_key_file)
        if not keys: raise SystemExit('No OpenRouter keys found')
        print(f'[keys] loaded {len(keys)} OpenRouter keys', flush=True)
        return [OpenAI(api_key=k, base_url='https://openrouter.ai/api/v1') for k in keys], args.model
    key=os.environ.get('OPENAI_API_KEY')
    if not key: raise SystemExit('OPENAI_API_KEY missing')
    return [OpenAI(api_key=key)], args.model

def parse_json(raw: str):
    raw=raw.strip(); raw=re.sub(r'^```(?:json)?\s*','',raw); raw=re.sub(r'\s*```$','',raw)
    return json.loads(raw)

def chunks(xs, n):
    for i in range(0, len(xs), n): yield xs[i:i+n]

def compact(row):
    ans=row['answer']
    if len(ans)>1600: ans=ans[:1600]+' [TRUNCATED]'
    return {'id': row['id'], 'question': row['question'], 'answer': ans}

def classify_batch(client_iter, model, rows, retries):
    payload=json.dumps([compact(r) for r in rows], ensure_ascii=False)
    prompt=f"""Classify each interview Q&A as knowledge_related or non_knowledge_related.

Definitions:
- knowledge_related: mainly factual, technical, biographical, chronological, institutional, product, research, or event-specific knowledge.
- non_knowledge_related: mainly personality, communication style, mental models, values, epistemic habits, taste, uncertainty handling, learning style, decision heuristics, or general worldview. Examples can appear, but the core value is style/mental-model rather than factual recall.

Return strict JSON only:
{{"items": [{{"id": "...", "label": "knowledge_related", "confidence": 0.0, "reason": "short"}}]}}

Q&A items:
{payload}"""
    for attempt in range(retries):
        try:
            client=next(client_iter)
            resp=client.chat.completions.create(model=model, messages=[{'role':'user','content':prompt}], temperature=0.0, max_tokens=1800)
            data=parse_json(resp.choices[0].message.content)
            by_id={str(x.get('id')): x for x in data.get('items', [])}
            out=[]
            for r in rows:
                x=by_id.get(r['id'])
                if not x: raise ValueError(f'missing id {r["id"]}')
                label=str(x.get('label','')).strip()
                if label not in {'knowledge_related','non_knowledge_related'}: raise ValueError(f'bad label {label}')
                out.append({**r, 'knowledge_label': label, 'knowledge_confidence': float(x.get('confidence',0.0)), 'knowledge_reason': str(x.get('reason','')).strip()})
            return out
        except Exception as exc:
            if attempt == retries-1:
                print(f'[batch] ERROR {type(exc).__name__}: {exc}', flush=True)
                return [{**r, 'knowledge_label':'classification_error', 'knowledge_confidence':0.0, 'knowledge_reason':f'{type(exc).__name__}: {exc}'} for r in rows]
            print(f'[batch] retry {attempt+1}: {type(exc).__name__}: {exc}', flush=True)
            time.sleep(3*(attempt+1))

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--input', type=Path, required=True)
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--nonknowledge-output', type=Path, required=True)
    ap.add_argument('--knowledge-output', type=Path)
    ap.add_argument('--api', choices=['openrouter','openai'], default='openrouter')
    ap.add_argument('--model', default='openrouter/owl-alpha')
    ap.add_argument('--openrouter-key-file', type=Path)
    ap.add_argument('--batch-size', type=int, default=8)
    ap.add_argument('--retries', type=int, default=3)
    ap.add_argument('--sleep', type=float, default=0.2)
    ap.add_argument('--retry-errors', action='store_true')
    args=ap.parse_args()
    rows=read_jsonl(args.input)
    existing=read_jsonl(args.output) if args.output.exists() else []
    done={r.get('id') for r in existing if r.get('knowledge_label') != 'classification_error' or not args.retry_errors}
    out=[r for r in existing if r.get('id') in done]
    remaining=[r for r in rows if r.get('id') not in done]
    clients,model=build_clients(args); client_iter=cycle(clients)
    print(f'[start] existing={len(existing)} kept={len(out)} remaining={len(remaining)} batch_size={args.batch_size}', flush=True)
    for bi,batch in enumerate(chunks(remaining,args.batch_size),1):
        recs=classify_batch(client_iter,model,batch,args.retries)
        out.extend(recs); write_jsonl(args.output,out)
        labels={k:sum(1 for r in recs if r.get('knowledge_label')==k) for k in ['non_knowledge_related','knowledge_related','classification_error']}
        print(f'[batch] {bi} size={len(batch)} {labels}', flush=True)
        time.sleep(args.sleep)
    nonk=[r for r in out if r.get('knowledge_label')=='non_knowledge_related']; know=[r for r in out if r.get('knowledge_label')=='knowledge_related']
    write_jsonl(args.nonknowledge_output, nonk)
    if args.knowledge_output: write_jsonl(args.knowledge_output, know)
    print(json.dumps({'total':len(out),'non_knowledge_related':len(nonk),'knowledge_related':len(know),'classification_error':sum(1 for r in out if r.get('knowledge_label')=='classification_error')}, ensure_ascii=False, indent=2), flush=True)
if __name__=='__main__': main()
