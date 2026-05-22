#!/usr/bin/env python3
from __future__ import annotations
import argparse, concurrent.futures as futures, json, re, subprocess, threading, time
from pathlib import Path

def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]

def load_keys(path: Path) -> list[str]:
    text = path.read_text(encoding='utf-8', errors='ignore')
    keys = []
    for key in re.findall(r'sk-or-v1-[A-Za-z0-9_-]+', text):
        if key not in keys:
            keys.append(key)
    return keys

class Pool:
    def __init__(self, keys, model, max_time=90):
        self.keys = keys
        self.model = model
        self.max_time = max_time
        self.lock = threading.Lock()
        self.i = 0
    def next_key(self):
        with self.lock:
            key = self.keys[self.i % len(self.keys)]
            self.i += 1
            return key
    def call(self, prompt, temp, max_tokens, retries=3):
        payload = json.dumps({'model': self.model, 'messages': [{'role': 'user', 'content': prompt}], 'temperature': temp, 'max_tokens': max_tokens})
        last = ''
        for attempt in range(retries):
            cmd = ['curl', '-sS', '--max-time', str(self.max_time), 'https://openrouter.ai/api/v1/chat/completions', '-H', 'Authorization: Bearer ' + self.next_key(), '-H', 'Content-Type: application/json', '-H', 'HTTP-Referer: https://douslab.uga.edu', '-H', 'X-Title: method-selector-rollout', '-d', payload]
            try:
                proc = subprocess.run(cmd, text=True, capture_output=True, timeout=self.max_time + 10)
                if proc.returncode != 0:
                    raise RuntimeError((proc.stderr or proc.stdout)[:800])
                data = json.loads(proc.stdout)
                if 'error' in data:
                    raise RuntimeError(str(data['error'])[:800])
                return data['choices'][0]['message']['content'].strip()
            except Exception as exc:
                last = f'{type(exc).__name__}: {exc}'
                time.sleep(1.5 * (attempt + 1))
        raise RuntimeError(last)

def parse_json(raw):
    txt = re.sub(r'^```(?:json)?\s*', '', raw.strip())
    txt = re.sub(r'\s*```$', '', txt)
    try:
        return json.loads(txt)
    except Exception:
        match = re.search(r'\{.*\}', txt, re.S)
        if match:
            try:
                return json.loads(match.group(0))
            except Exception:
                return {}
    return {}

def parse_score(raw):
    data = parse_json(raw)
    try:
        score = int(data.get('score'))
        if 1 <= score <= 5:
            return score, str(data.get('reason', ''))
    except Exception:
        pass
    match = re.search(r'"?score"?\s*[:=]\s*([1-5])', raw, re.I) or re.search(r'\b([1-5])\b', raw)
    if match:
        return int(match.group(1)), raw[:500]
    return None, 'judge_parse_error: ' + raw[:500]

def selector_prompt(target, question, candidates):
    cand_text = '\n\n'.join(f'Candidate {name}:\n{answer}' for name, answer in candidates.items())
    labels = '|'.join(candidates)
    return f"""Select the candidate answer most likely to match {target}'s real interview answer.

You do not have the held-out answer. Use only the question and candidate answers.

Selection criteria:
1. Directly answers the question actually asked.
2. Avoids invented specifics when the question lacks context.
3. Captures a concrete stance or recurring idea, not just generic persona.
4. Natural interview length and tone for {target}.
5. Prefer concise bounded answers for elliptical/context-dependent questions; prefer richer grounded answers for broad self-contained questions.
6. A sampled rollout can be better if it is more direct and grounded, but reject it if it drifts, over-explains, or adds unsupported details.

Question:
{question}

{cand_text}

Return strict JSON only: {{"choice": "{labels}", "reason": "short reason"}}"""

def judge_prompt(question, real, pred):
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

def good_by_id(path: Path, tests: dict[str, dict]) -> dict[str, dict]:
    out = {}
    for row in read_jsonl(path):
        tid = row.get('test_id')
        if tid in tests and isinstance(row.get('content_similarity_score'), int) and not row.get('error'):
            out[tid] = row
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', type=Path, default=Path('datasets/interviewsim_style_balanced_benchmark'))
    ap.add_argument('--test-file', default='qa_test_nonknowledge_style_clean_postmin10.jsonl')
    ap.add_argument('--workers', type=int, default=48)
    ap.add_argument('--model', default='openrouter/owl-alpha')
    ap.add_argument('--openrouter-key-file', type=Path, default=Path('/home/myid/jl57095/TwinMarket/openrouter_caption_with_P_wave.py'))
    ap.add_argument('--overwrite', action='store_true')
    args = ap.parse_args()

    runs = args.dataset / 'interviewsim_runs'
    tests = {row['id']: row for row in read_jsonl(args.dataset / args.test_file)}
    files = {
        'router': runs / 'skill_memory_router_doyouthink_test_nonknowledge_style_clean_postmin10_policyv2_parallel_predictions.jsonl',
        'chronological': runs / 'chronological_test_nonknowledge_parallel_predictions.jsonl',
        'interviewsim': runs / 'interviewsim_test_nonknowledge_parallel_predictions.jsonl',
        'anchored_k20': runs / 'skill_memory_anchored_test_nonknowledge_style_clean_postmin10_policyv2_anchor_k20_parallel_predictions.jsonl',
        'rollout_t07': runs / 'skill_memory_rollout_t07_test_predictions.jsonl',
    }
    by = {name: good_by_id(path, tests) for name, path in files.items()}
    keys = load_keys(args.openrouter_key_file)
    if not keys:
        raise SystemExit('No OpenRouter keys')
    pool = Pool(keys, args.model)
    out_path = runs / 'method_selected_with_rollout_t07_test_nonknowledge_style_clean_postmin10_predictions.jsonl'
    rows = [] if args.overwrite or not out_path.exists() else read_jsonl(out_path)
    if rows and not args.overwrite:
        before = len(rows)
        rows = [row for row in rows if not row.get('error') and isinstance(row.get('content_similarity_score'), int)]
        print('retry_filter dropped', before - len(rows), 'kept', len(rows), flush=True)
    done = {row['test_id'] for row in rows if isinstance(row.get('content_similarity_score'), int)}
    tasks = []
    for tid in sorted(tests):
        if tid in done:
            continue
        cand = {name: data[tid] for name, data in by.items() if tid in data}
        if all(name in cand for name in ['router', 'chronological', 'interviewsim']) and len(cand) >= 3:
            tasks.append(tid)
    print('coverage', {k: len(v) for k, v in by.items()}, 'tasks', len(tasks), 'existing', len(rows), 'output', out_path, flush=True)

    def run_one(tid):
        test = tests[tid]
        cand_all = {name: data[tid] for name, data in by.items() if tid in data}
        order = ['router', 'chronological', 'interviewsim', 'anchored_k20', 'rollout_t07']
        cand = {name: cand_all[name] for name in order if name in cand_all}
        target = test.get('target') or test.get('subject_slug') or next(iter(cand.values())).get('target')
        answers = {name: row.get('generated_answer', '') for name, row in cand.items()}
        try:
            raw = pool.call(selector_prompt(target, test['question'], answers), 0.0, 300)
            data = parse_json(raw)
            choice = str(data.get('choice', 'router')).lower()
            if choice not in answers:
                choice = 'router'
            pred = answers[choice]
            score, reason = parse_score(pool.call(judge_prompt(test['question'], test['answer'], pred), 0.0, 300))
            rec = cand[choice].copy()
            rec.update({'method': 'method_selected_with_rollout_t07', 'selected_from': choice, 'selector_reason': str(data.get('reason', ''))[:500], 'generated_answer': pred, 'content_similarity_score': score, 'content_similarity_reason': reason, 'candidate_names': list(cand)})
            return rec
        except Exception as exc:
            return {'method': 'method_selected_with_rollout_t07', 'test_id': tid, 'subject_id': test.get('subject_id'), 'target': target, 'question': test.get('question'), 'real_answer': test.get('answer'), 'generated_answer': '', 'candidate_names': list(cand), 'error': f'{type(exc).__name__}: {exc}'}

    with futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(run_one, tid): tid for tid in tasks}
        for n, fut in enumerate(futures.as_completed(futs), 1):
            rec = fut.result()
            rows.append(rec)
            out_path.write_text('\n'.join(json.dumps(row, ensure_ascii=False) for row in rows) + '\n', encoding='utf-8')
            print(f"done {n}/{len(tasks)} choice={rec.get('selected_from')} score={rec.get('content_similarity_score')} err={bool(rec.get('error'))}", flush=True)
    scores = [row['content_similarity_score'] for row in rows if isinstance(row.get('content_similarity_score'), int)]
    print(json.dumps({'predictions': len(rows), 'judged': len(scores), 'errors': sum(1 for row in rows if row.get('error')), 'avg': round(sum(scores) / len(scores), 3) if scores else None, 'output': str(out_path)}, ensure_ascii=False), flush=True)

if __name__ == '__main__':
    main()
