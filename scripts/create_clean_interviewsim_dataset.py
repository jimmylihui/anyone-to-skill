#!/usr/bin/env python3
from __future__ import annotations
import argparse, json, hashlib, re
from pathlib import Path
from collections import Counter

def read_jsonl(p):
    return [json.loads(l) for l in Path(p).read_text(errors='ignore').splitlines() if l.strip()]

def write_jsonl(p, rows):
    p=Path(p); p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text('\n'.join(json.dumps(r, ensure_ascii=False) for r in rows)+('\n' if rows else ''), encoding='utf-8')

def clean_ws(s): return re.sub(r'\s+', ' ', (s or '')).strip()

def qa_ok(q):
    question=clean_ws(q.get('question',''))
    answer=clean_ws(q.get('answer',''))
    qw=len(question.split()); aw=len(answer.split())
    if not question or not answer: return False
    if qw < 3 or qw > 220: return False
    if aw < 5 or aw > 1200: return False
    bad=['subscribe to rss','click to go to','view our e-brochure','skip navigation','all rights reserved']
    blob=(question+' '+answer[:300]).lower()
    if any(x in blob for x in bad): return False
    return True

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--input',default='datasets/interviewsim_style'); ap.add_argument('--output',default='datasets/interviewsim_style_clean')
    args=ap.parse_args(); src=Path(args.input); out=Path(args.output); out.mkdir(parents=True, exist_ok=True)
    subjects=read_jsonl(src/'subjects.jsonl'); transcripts=read_jsonl(src/'transcripts.jsonl'); qas=read_jsonl(src/'qa_all.jsonl')
    cleaned=[]; seen=set(); removed=Counter()
    for q in qas:
        q['question']=clean_ws(q.get('question','')); q['answer']=clean_ws(q.get('answer',''))
        if not qa_ok(q): removed['qa_quality_filter']+=1; continue
        key=hashlib.sha1((q['subject_id']+'|'+q['question'].lower()+'|'+q['answer'].lower()).encode('utf-8','ignore')).hexdigest()
        if key in seen: removed['duplicate_qa']+=1; continue
        seen.add(key); cleaned.append(q)
    valid_subject_ids={q['subject_id'] for q in cleaned}
    valid_transcript_ids={q['transcript_id'] for q in cleaned}
    subjects=[s for s in subjects if s['id'] in valid_subject_ids]
    qa_counts=Counter(q['subject_id'] for q in cleaned)
    for s in subjects: s['qa_count']=qa_counts[s['id']]
    transcripts=[t for t in transcripts if t['id'] in valid_transcript_ids]
    train=[q for q in cleaned if q['split']=='train']; test=[q for q in cleaned if q['split']=='test']
    write_jsonl(out/'subjects.jsonl', subjects); write_jsonl(out/'transcripts.jsonl', transcripts); write_jsonl(out/'qa_all.jsonl', cleaned); write_jsonl(out/'qa_train.jsonl', train); write_jsonl(out/'qa_test.jsonl', test)
    split_counts=Counter(t['split'] for t in transcripts); qa_split=Counter(q['split'] for q in cleaned)
    stats={
      'source_dir':str(src), 'clean_policy': {'keep_only_subjects_with_valid_qa': True, 'qa_filters':'3-220 question words, 5-1200 answer words, boilerplate removal, exact QA dedupe'},
      'subject_count':len(subjects), 'transcript_count':len(transcripts), 'train_transcript_count':split_counts.get('train',0), 'test_transcript_count':split_counts.get('test',0),
      'qa_count':len(cleaned), 'train_qa_count':qa_split.get('train',0), 'test_qa_count':qa_split.get('test',0),
      'avg_qa_per_subject':round(len(cleaned)/max(1,len(subjects)),2), 'avg_qa_per_transcript':round(len(cleaned)/max(1,len(transcripts)),2),
      'category_subject_counts':dict(Counter(s['person_category'] for s in subjects)),
      'category_qa_counts':dict(Counter(q['person_category'] for q in cleaned)),
      'removed':dict(removed),
      'coverage_vs_interviewsim_percent': {'subjects': round(100*len(subjects)/1000,2), 'transcripts': round(100*len(transcripts)/23536,2), 'qa_pairs': round(100*len(cleaned)/671424,2)}
    }
    (out/'dataset_card.json').write_text(json.dumps(stats,indent=2,ensure_ascii=False),encoding='utf-8')
    md=['# Clean InterviewSim-Style Dataset','',f"Subjects: {stats['subject_count']}",f"Transcripts: {stats['transcript_count']}",f"Q&A pairs: {stats['qa_count']}",f"Train/test Q&A: {stats['train_qa_count']} / {stats['test_qa_count']}",'','## Removed']
    for k,v in stats['removed'].items(): md.append(f'- {k}: {v}')
    md += ['','## Category Subjects']
    for k,v in sorted(stats['category_subject_counts'].items()): md.append(f'- {k}: {v}')
    (out/'README.md').write_text('\n'.join(md)+'\n',encoding='utf-8')
    print(json.dumps(stats,indent=2,ensure_ascii=False))
if __name__=='__main__': main()
