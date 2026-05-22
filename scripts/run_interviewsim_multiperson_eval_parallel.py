#!/usr/bin/env python3
from __future__ import annotations
import argparse, json, statistics, threading, time
from collections import defaultdict
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
from openai import OpenAI
from run_interviewsim_multiperson_eval import read_jsonl, write_jsonl, extract_openrouter_keys, format_examples, make_retrievers, select_tests, judge

def build_prompt(target, question, context):
    context_text = format_examples(context)
    if context_text:
        return f"""You are simulating {target} using historical interview Q&A examples from the same person.

Historical examples:
{context_text}

Held-out interview question:
{question}

Answer as {target} would answer in an interview. Use the examples for factual grounding, worldview, and speaking style. Do not mention that you are an AI or that you saw examples."""
    return f"""Answer the following interview question as {target} would answer it.

Question:
{question}

Do not mention that you are an AI."""

def call_openrouter(client, model, prompt, temp, max_tokens):
    resp = client.chat.completions.create(model=model, messages=[{'role':'user','content':prompt}], temperature=temp, max_tokens=max_tokens)
    return resp.choices[0].message.content.strip()

def worker_task(task, clients, model, retries, judge_enabled):
    idx, item, method, context = task
    target = item.get('target') or item.get('subject_slug')
    key_idx = idx % len(clients)
    last_err = None
    for attempt in range(retries):
        client = clients[(key_idx + attempt) % len(clients)]
        try:
            pred = call_openrouter(client, model, build_prompt(target, item['question'], context), 0.3, 700)
            rec = {
                'method': method, 'test_id': item['id'], 'subject_id': item['subject_id'],
                'subject_slug': item.get('subject_slug'), 'target': target, 'category': item.get('person_category'),
                'question': item['question'], 'real_answer': item['answer'], 'generated_answer': pred,
                'url': item.get('url'), 'context_ids': [c['id'] for c in context]
            }
            if judge_enabled:
                judge_client = clients[(key_idx + attempt + 7) % len(clients)]
                score, reason = judge(iter([judge_client]), model, item['question'], item['answer'], pred, 1)
                rec['content_similarity_score'] = score
                rec['content_similarity_reason'] = reason
            return idx, rec, None
        except Exception as e:
            last_err = f'{type(e).__name__}: {e}'
            time.sleep(1.5 * (attempt + 1))
    rec = {
        'method': method, 'test_id': item['id'], 'subject_id': item['subject_id'],
        'subject_slug': item.get('subject_slug'), 'target': target, 'category': item.get('person_category'),
        'question': item['question'], 'real_answer': item['answer'], 'generated_answer': '',
        'url': item.get('url'), 'context_ids': [c['id'] for c in context], 'error': last_err
    }
    return idx, rec, last_err

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', type=Path, required=True)
    ap.add_argument('--train-file', default='qa_train.jsonl')
    ap.add_argument('--test-file', default='qa_test.jsonl')
    ap.add_argument('--model', default='openrouter/owl-alpha')
    ap.add_argument('--openrouter-key-file', type=Path, default=Path('/home/myid/jl57095/TwinMarket/openrouter_caption_with_P_wave.py'))
    ap.add_argument('--methods', nargs='+', default=['interviewsim'])
    ap.add_argument('--limit', type=int, default=200)
    ap.add_argument('--memory-k', type=int, default=12)
    ap.add_argument('--chrono-examples', type=int, default=80)
    ap.add_argument('--workers', type=int, default=16)
    ap.add_argument('--judge', action='store_true')
    ap.add_argument('--retries', type=int, default=2)
    ap.add_argument('--seed', type=int, default=57095)
    ap.add_argument('--overwrite', action='store_true')
    ap.add_argument('--retry-bad', action='store_true', help='Drop existing rows with generation errors or missing judge scores and rerun them')
    args = ap.parse_args()

    train = read_jsonl(args.dataset / args.train_file)
    test = read_jsonl(args.dataset / args.test_file)
    train_by = defaultdict(list)
    for q in sorted(train, key=lambda r: (r.get('date',''), r.get('id',''))):
        train_by[q['subject_id']].append(q)
    test_rows = select_tests(test, train_by, args.limit, args.seed)
    keys = extract_openrouter_keys(args.openrouter_key_file)
    if not keys:
        raise SystemExit('No OpenRouter keys found')
    clients = [OpenAI(api_key=k, base_url='https://openrouter.ai/api/v1', timeout=45.0, max_retries=0) for k in keys]
    print(f'[data] train={len(train)} test={len(test)} selected={len(test_rows)} subjects={len(set(q["subject_id"] for q in test_rows))}', flush=True)
    print(f'[keys] loaded={len(keys)} workers={args.workers}', flush=True)
    retrieve = make_retrievers(train_by) if any(m in args.methods for m in ['memory','interviewsim']) else None
    out_dir = args.dataset / 'interviewsim_runs'
    out_dir.mkdir(exist_ok=True)
    summary = []
    suffix = Path(args.test_file).stem.replace('qa_test','test')

    for method in args.methods:
        out_path = out_dir / f'{method}_{suffix}_parallel_predictions.jsonl'
        rows = [] if args.overwrite or not out_path.exists() else read_jsonl(out_path)
        if args.retry_bad and rows:
            before = len(rows)
            rows = [r for r in rows if not r.get('error') and (not args.judge or isinstance(r.get('content_similarity_score'), int))]
            print(f'[retry-bad] {method} dropped={before-len(rows)} kept={len(rows)}', flush=True)
        done = {r['test_id'] for r in rows}
        tasks = []
        for i, item in enumerate(test_rows):
            if item['id'] in done:
                continue
            sid = item['subject_id']
            if method == 'simple':
                context = []
            elif method == 'chronological':
                context = train_by[sid][:args.chrono_examples]
            elif method in ['memory','interviewsim']:
                context = retrieve(sid, item['question'], args.memory_k)
            else:
                raise SystemExit(f'unknown method {method}')
            tasks.append((i, item, method, context))
        print(f'[method] {method} existing={len(rows)} todo={len(tasks)} total={len(test_rows)} output={out_path}', flush=True)
        lock = threading.Lock()
        completed = 0
        errors = 0
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            futures = [ex.submit(worker_task, t, clients, args.model, args.retries, args.judge) for t in tasks]
            for fut in as_completed(futures):
                idx, rec, err = fut.result()
                completed += 1
                if err:
                    errors += 1
                with lock:
                    rows.append(rec)
                    write_jsonl(out_path, sorted(rows, key=lambda r: r.get('test_id','')))
                print(f"  done {completed}/{len(tasks)} err={errors} target={rec.get('target')} score={rec.get('content_similarity_score')}", flush=True)
        scores = [r.get('content_similarity_score') for r in rows if isinstance(r.get('content_similarity_score'), int)]
        method_summary = {
            'method': method, 'predictions': len(rows), 'errors': sum(1 for r in rows if r.get('error')),
            'judged': len(scores), 'avg_content_similarity': round(statistics.mean(scores), 3) if scores else None,
            'output': str(out_path)
        }
        summary.append(method_summary)
        print(json.dumps(method_summary, ensure_ascii=False), flush=True)
    summary_path = out_dir / 'parallel_nonknowledge_summary.json'
    summary_path.write_text(json.dumps({'dataset': str(args.dataset), 'train_file': args.train_file, 'test_file': args.test_file, 'model': args.model, 'limit': args.limit, 'workers': args.workers, 'summary': summary}, indent=2, ensure_ascii=False), encoding='utf-8')
    print('[done]', summary_path, flush=True)

if __name__ == '__main__':
    main()
