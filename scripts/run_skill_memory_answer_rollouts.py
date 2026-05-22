#!/usr/bin/env python3
from __future__ import annotations
import argparse, json, re, subprocess, sys, threading, time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_interviewsim_multiperson_eval import read_jsonl, extract_openrouter_keys, select_tests
from run_skill_multiperson_eval_parallel import slugify, build_skill_memory_prompt, judge_prompt, parse_score, make_retrievers, make_question_retrievers

class OpenRouterPool:
    def __init__(self, keys, model, max_time=90):
        self.keys=keys; self.model=model; self.max_time=max_time; self.lock=threading.Lock(); self.i=0
    def next_key(self):
        with self.lock:
            k=self.keys[self.i%len(self.keys)]; self.i+=1; return k
    def call(self,prompt,temperature,max_tokens,retries=3):
        payload=json.dumps({"model":self.model,"messages":[{"role":"user","content":prompt}],"temperature":temperature,"max_tokens":max_tokens})
        last=''
        for attempt in range(retries):
            cmd=["curl","-sS","--max-time",str(self.max_time),"https://openrouter.ai/api/v1/chat/completions","-H","Authorization: Bearer "+self.next_key(),"-H","Content-Type: application/json","-H","HTTP-Referer: https://douslab.uga.edu","-H","X-Title: skill-memory-rollouts","-d",payload]
            try:
                proc=subprocess.run(cmd,text=True,capture_output=True,timeout=self.max_time+10)
                if proc.returncode!=0: raise RuntimeError((proc.stderr or proc.stdout)[:800])
                data=json.loads(proc.stdout)
                if 'error' in data: raise RuntimeError(str(data['error'])[:800])
                return data['choices'][0]['message']['content'].strip()
            except Exception as exc:
                last=f"{type(exc).__name__}: {exc}"; time.sleep(1.5*(attempt+1))
        raise RuntimeError(last)

def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(json.dumps(r,ensure_ascii=False) for r in rows)+('\n' if rows else ''), encoding='utf-8')

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--dataset',type=Path,required=True)
    ap.add_argument('--train-file',default='qa_train_nonknowledge_style_clean_postmin10_inner_minus_val4.jsonl')
    ap.add_argument('--test-file',required=True)
    ap.add_argument('--skill-dir-name',default='style_clean_postmin10_policy_skills')
    ap.add_argument('--output-name',required=True)
    ap.add_argument('--temperatures',nargs='+',type=float,default=[0.7])
    ap.add_argument('--rollouts-per-temp',type=int,default=1)
    ap.add_argument('--memory-k',type=int,default=12)
    ap.add_argument('--workers',type=int,default=48)
    ap.add_argument('--retries',type=int,default=3)
    ap.add_argument('--model',default='openrouter/owl-alpha')
    ap.add_argument('--openrouter-key-file',type=Path,default=Path('/home/myid/jl57095/TwinMarket/openrouter_caption_with_P_wave.py'))
    ap.add_argument('--retriever-mode',choices=['qa','question'],default='qa')
    ap.add_argument('--overwrite',action='store_true')
    args=ap.parse_args()
    train=read_jsonl(args.dataset/args.train_file); test=read_jsonl(args.dataset/args.test_file)
    train_by=defaultdict(list)
    for q in sorted(train,key=lambda r:(r.get('date',''),r.get('id',''))): train_by[q['subject_id']].append(q)
    test_rows=select_tests(test,train_by,0,57095)
    subject_ids=sorted({q['subject_id'] for q in test_rows})
    subjects={}
    for row in train+test:
        sid=row.get('subject_id')
        if sid in subject_ids and sid not in subjects: subjects[sid]=row.get('target') or row.get('subject_slug') or sid
    skill_dir=args.dataset/args.skill_dir_name
    def skill_path(sid): return skill_dir/f"{slugify(subjects.get(sid,sid))}__{sid}.md"
    skill_text={sid:skill_path(sid).read_text(encoding='utf-8',errors='replace') for sid in subject_ids}
    retrieve=make_question_retrievers(train_by) if args.retriever_mode=='question' else make_retrievers(train_by)
    keys=extract_openrouter_keys(args.openrouter_key_file)
    if not keys: raise SystemExit('No OpenRouter keys found')
    pool=OpenRouterPool(keys,args.model)
    out=args.dataset/'interviewsim_runs'/args.output_name
    rows=[] if args.overwrite or not out.exists() else read_jsonl(out)
    done={(r['test_id'],r.get('rollout_id')) for r in rows if not r.get('error') and isinstance(r.get('content_similarity_score'),int)}
    tasks=[]
    for item in test_rows:
        for temp in args.temperatures:
            for j in range(args.rollouts_per_temp):
                rid=f"t{temp}_r{j}"
                if (item['id'],rid) not in done: tasks.append((item,temp,j,rid))
    print(f"[rollout] existing={len(rows)} todo={len(tasks)} total_items={len(test_rows)} output={out}", flush=True)
    lock=threading.Lock(); completed=0; errors=0
    def one(task):
        item,temp,j,rid=task; sid=item['subject_id']; target=item.get('target') or item.get('subject_slug') or subjects.get(sid,sid); context=retrieve(sid,item['question'],args.memory_k)
        try:
            pred=pool.call(build_skill_memory_prompt(target,skill_text[sid],context,item['question']),temp,900,args.retries)
            score,reason=parse_score(pool.call(judge_prompt(item['question'],item['answer'],pred),0.0,300,args.retries))
            return {'method':'skill_memory_rollout','rollout_id':rid,'temperature':temp,'test_id':item['id'],'subject_id':sid,'subject_slug':item.get('subject_slug'),'target':target,'category':item.get('person_category'),'question':item['question'],'real_answer':item['answer'],'generated_answer':pred,'url':item.get('url'),'skill_path':str(skill_path(sid)),'context_ids':[c['id'] for c in context],'content_similarity_score':score,'content_similarity_reason':reason}
        except Exception as exc:
            return {'method':'skill_memory_rollout','rollout_id':rid,'temperature':temp,'test_id':item['id'],'subject_id':sid,'target':target,'question':item['question'],'real_answer':item['answer'],'generated_answer':'','error':f"{type(exc).__name__}: {exc}"}
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs={ex.submit(one,t):t for t in tasks}
        for fut in as_completed(futs):
            rec=fut.result()
            with lock:
                rows.append(rec); completed+=1; errors+=bool(rec.get('error')); write_jsonl(out,rows)
                print(f"done {completed}/{len(tasks)} err={errors} rid={rec.get('rollout_id')} target={rec.get('target')} score={rec.get('content_similarity_score')}", flush=True)
    scores=[r['content_similarity_score'] for r in rows if isinstance(r.get('content_similarity_score'),int)]
    print(json.dumps({'rows':len(rows),'judged':len(scores),'errors':sum(1 for r in rows if r.get('error')),'avg':round(sum(scores)/len(scores),3) if scores else None,'output':str(out)},ensure_ascii=False), flush=True)
if __name__=='__main__': main()
