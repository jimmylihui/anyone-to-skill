#!/usr/bin/env python3
from __future__ import annotations
import argparse, json, os, re, statistics, time, random
from collections import defaultdict
from itertools import cycle
from pathlib import Path
from typing import Iterable
from openai import OpenAI

try:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity
except Exception:
    TfidfVectorizer=None; cosine_similarity=None

def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text(encoding='utf-8').splitlines() if l.strip()]

def write_jsonl(path: Path, rows: Iterable[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(json.dumps(r, ensure_ascii=False) for r in rows)+('\n' if rows else ''), encoding='utf-8')

def extract_openrouter_keys(path: Path|None) -> list[str]:
    keys=[]
    if path and path.exists():
        keys.extend(re.findall(r'sk-or-v1-[A-Za-z0-9_-]+', path.read_text(encoding='utf-8', errors='replace')))
    if os.environ.get('OPENROUTER_API_KEYS'):
        keys.extend([k.strip() for k in re.split(r'[,\s]+', os.environ['OPENROUTER_API_KEYS']) if k.strip()])
    if os.environ.get('OPENROUTER_API_KEY'):
        keys.append(os.environ['OPENROUTER_API_KEY'].strip())
    out=[]; seen=set()
    for k in keys:
        if k and k not in seen: seen.add(k); out.append(k)
    return out

def build_clients(args):
    if args.api=='openrouter':
        keys=extract_openrouter_keys(args.openrouter_key_file)
        if not keys: raise SystemExit('No OpenRouter key found')
        print(f'[keys] loaded {len(keys)} OpenRouter keys', flush=True)
        return [OpenAI(api_key=k, base_url='https://openrouter.ai/api/v1') for k in keys], args.model
    key=os.environ.get('OPENAI_API_KEY')
    if not key: raise SystemExit('OPENAI_API_KEY missing')
    return [OpenAI(api_key=key)], args.model

def format_examples(examples):
    return '\n\n'.join(f"Example {i}\nQ: {e['question']}\nA: {e['answer']}" for i,e in enumerate(examples,1))

def make_retrievers(train_by_subject):
    if TfidfVectorizer is None: raise SystemExit('scikit-learn missing')
    cache={}
    for sid, rows in train_by_subject.items():
        if len(rows)<2: continue
        docs=[r['question']+'\n'+r['answer'] for r in rows]
        vec=TfidfVectorizer(stop_words='english', max_features=12000, ngram_range=(1,2))
        mat=vec.fit_transform(docs)
        cache[sid]=(rows, vec, mat)
    def retrieve(sid, question, k):
        if sid not in cache: return []
        rows, vec, mat=cache[sid]
        scores=cosine_similarity(vec.transform([question]), mat).ravel()
        idxs=scores.argsort()[::-1][:k]
        return [rows[int(i)] for i in idxs]
    return retrieve

def select_tests(test_rows, train_by_subject, limit, seed):
    eligible=[q for q in test_rows if train_by_subject.get(q['subject_id'])]
    if not limit or len(eligible)<=limit: return eligible
    rng=random.Random(seed)
    by_sub=defaultdict(list)
    for q in eligible: by_sub[q['subject_id']].append(q)
    for rows in by_sub.values(): rng.shuffle(rows)
    selected=[]
    while len(selected)<limit and any(by_sub.values()):
        for sid in sorted(by_sub):
            if by_sub[sid] and len(selected)<limit: selected.append(by_sub[sid].pop())
    return selected

def generate(client_iter, model, target, method, question, context, retries):
    context_text=format_examples(context)
    if context_text:
        user=f'''You are simulating {target} using historical interview Q&A examples from the same person.\n\nHistorical examples:\n{context_text}\n\nHeld-out interview question:\n{question}\n\nAnswer as {target} would answer in an interview. Use the examples for factual grounding, worldview, and speaking style. Do not mention that you are an AI or that you saw examples.'''
    else:
        user=f'''Answer the following interview question as {target} would answer it.\n\nQuestion:\n{question}\n\nDo not mention that you are an AI.'''
    for attempt in range(retries):
        try:
            resp=next(client_iter).chat.completions.create(model=model, messages=[{'role':'user','content':user}], temperature=0.3, max_tokens=700)
            return resp.choices[0].message.content.strip()
        except Exception as e:
            if attempt==retries-1: raise
            print(f'    retry gen {attempt+1}: {type(e).__name__}: {e}', flush=True); time.sleep(2*(attempt+1))
    return ''

def judge(client_iter, model, question, real, pred, retries):
    prompt=f'''You are evaluating personality simulation against a held-out real interview answer.\n\nQuestion:\n{question}\n\nReal held-out answer:\n{real}\n\nGenerated answer:\n{pred}\n\nScore content similarity from 1 to 5:\n5 = highly similar meaning and key ideas\n4 = mostly similar with minor omissions\n3 = moderate overlap\n2 = weak overlap or mostly generic\n1 = contradiction or missing the real content\n\nReturn strict JSON: {{"score": 1, "reason": "short reason"}}'''
    for attempt in range(retries):
        try:
            resp=next(client_iter).chat.completions.create(model=model, messages=[{'role':'user','content':prompt}], temperature=0.0, max_tokens=250)
            raw=resp.choices[0].message.content.strip()
            raw=re.sub(r'^```(?:json)?\s*','',raw); raw=re.sub(r'\s*```$','',raw)
            data=json.loads(raw)
            return int(data.get('score')), str(data.get('reason',''))
        except Exception as e:
            if attempt==retries-1: return None, f'judge_error: {type(e).__name__}: {e}'
            time.sleep(2*(attempt+1))
    return None,'judge_error'

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--dataset', type=Path, required=True)
    ap.add_argument('--train-file', default='qa_train.jsonl')
    ap.add_argument('--test-file', default='qa_test.jsonl')
    ap.add_argument('--api', choices=['openrouter','openai'], default='openrouter')
    ap.add_argument('--model', default='openrouter/owl-alpha')
    ap.add_argument('--openrouter-key-file', type=Path, default=Path('/home/myid/jl57095/TwinMarket/openrouter_caption_with_P_wave.py'))
    ap.add_argument('--methods', nargs='+', default=['memory'])
    ap.add_argument('--limit', type=int, default=200)
    ap.add_argument('--memory-k', type=int, default=12)
    ap.add_argument('--chrono-examples', type=int, default=80)
    ap.add_argument('--judge', action='store_true')
    ap.add_argument('--retries', type=int, default=2)
    ap.add_argument('--sleep', type=float, default=0.1)
    ap.add_argument('--seed', type=int, default=57095)
    ap.add_argument('--overwrite', action='store_true')
    args=ap.parse_args()
    train=read_jsonl(args.dataset/args.train_file); test=read_jsonl(args.dataset/args.test_file)
    train_by=defaultdict(list)
    for q in sorted(train, key=lambda r:(r.get('date',''), r.get('id',''))): train_by[q['subject_id']].append(q)
    test_rows=select_tests(test, train_by, args.limit, args.seed)
    print(f'[data] train={len(train)} test={len(test)} selected={len(test_rows)} subjects={len(set(q["subject_id"] for q in test_rows))}', flush=True)
    clients,model=build_clients(args); client_iter=cycle(clients)
    retrieve=make_retrievers(train_by) if any(m in args.methods for m in ['memory','interviewsim']) else None
    out_dir=args.dataset/'interviewsim_runs'; out_dir.mkdir(exist_ok=True)
    summary=[]
    for method in args.methods:
        suffix=(Path(args.test_file).stem).replace('qa_test','test')
        out_path=out_dir/f'{method}_{suffix}_multiperson_predictions.jsonl'
        rows=[] if args.overwrite or not out_path.exists() else read_jsonl(out_path)
        done={r['test_id'] for r in rows}
        print(f'[method] {method} existing={len(rows)} total={len(test_rows)}', flush=True)
        for i,item in enumerate(test_rows,1):
            if item['id'] in done: continue
            sid=item['subject_id']; target=item.get('target') or item.get('subject_slug')
            if method=='simple': context=[]
            elif method=='chronological': context=train_by[sid][:args.chrono_examples]
            elif method in ['memory','interviewsim']: context=retrieve(sid,item['question'],args.memory_k)
            else: raise SystemExit(f'unknown method {method}')
            print(f'  {i}/{len(test_rows)} {method} {target} context={len(context)}', flush=True)
            pred=generate(client_iter,model,target,method,item['question'],context,args.retries)
            rec={'method':method,'test_id':item['id'],'subject_id':sid,'subject_slug':item.get('subject_slug'),'target':target,'category':item.get('person_category'),'question':item['question'],'real_answer':item['answer'],'generated_answer':pred,'url':item.get('url'),'context_ids':[c['id'] for c in context]}
            if args.judge:
                score,reason=judge(client_iter,model,item['question'],item['answer'],pred,args.retries)
                rec['content_similarity_score']=score; rec['content_similarity_reason']=reason
                print(f'    score={score} {reason[:90]}', flush=True)
            rows.append(rec); write_jsonl(out_path, rows); done.add(item['id']); time.sleep(args.sleep)
        scores=[r.get('content_similarity_score') for r in rows if isinstance(r.get('content_similarity_score'),int)]
        ms={'method':method,'predictions':len(rows),'judged':len(scores),'avg_content_similarity':round(statistics.mean(scores),3) if scores else None,'output':str(out_path)}
        summary.append(ms); print(json.dumps(ms,ensure_ascii=False), flush=True)
    (out_dir/'multiperson_summary.json').write_text(json.dumps({'dataset':str(args.dataset),'train_file':args.train_file,'test_file':args.test_file,'model':model,'limit':args.limit,'summary':summary},indent=2,ensure_ascii=False),encoding='utf-8')
    print('[done]', out_dir/'multiperson_summary.json', flush=True)
if __name__=='__main__': main()
