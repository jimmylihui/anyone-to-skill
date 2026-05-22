#!/usr/bin/env python3
from __future__ import annotations
import argparse,json,re,hashlib
from pathlib import Path
from collections import Counter,defaultdict

def read_jsonl(p): return [json.loads(l) for l in Path(p).read_text(errors='ignore').splitlines() if l.strip()]
def write_jsonl(p,rows):
 p=Path(p); p.parent.mkdir(parents=True,exist_ok=True); p.write_text('\n'.join(json.dumps(r,ensure_ascii=False) for r in rows)+('\n' if rows else ''),encoding='utf-8')
def clean_ws(s): return re.sub(r'\s+',' ',(s or '')).strip()
def canon_name(name):
 s=name.lower(); s=re.sub(r'\b(sir|dame|lord|general|admiral|lt\.|congressman|dr\.)\b','',s)
 s=re.sub(r'\b(ph\.?d\.?|m\.?d\.?|sc\.?d\.?|m\.?sc\.?|usaf|usn|usa|jr\.?|sr\.?)\b','',s)
 s=re.sub(r'[^a-z0-9]+',' ',s); return re.sub(r'\s+',' ',s).strip()
def slugify(s): return re.sub(r'[^a-z0-9]+','-',s.lower()).strip('-')[:90]
def qa_ok(q):
 q['question']=clean_ws(q.get('question','')); q['answer']=clean_ws(q.get('answer',''))
 qw=len(q['question'].split()); aw=len(q['answer'].split())
 if qw<3 or qw>220 or aw<5 or aw>1200: return False
 blob=(q['question']+' '+q['answer'][:300]).lower()
 if any(x in blob for x in ['subscribe to rss','click to go to','view our e-brochure','skip navigation','all rights reserved']): return False
 return True

def main():
 ap=argparse.ArgumentParser(); ap.add_argument('--input',default='datasets/interviewsim_style'); ap.add_argument('--output',default='datasets/interviewsim_style_clean_canonical')
 args=ap.parse_args(); src=Path(args.input); out=Path(args.output); out.mkdir(parents=True,exist_ok=True)
 subjects=read_jsonl(src/'subjects.jsonl'); transcripts=read_jsonl(src/'transcripts.jsonl'); qas=read_jsonl(src/'qa_all.jsonl')
 subj_by_id={s['id']:s for s in subjects}
 groups=defaultdict(list)
 for s in subjects: groups[canon_name(s['target'])].append(s)
 # Canonical record per normalized target.
 canon_records={}; old_to_new={}
 for cname,items in groups.items():
  # Prefer record with most transcripts, then shortest clean display name.
  best=sorted(items,key=lambda s:(-s.get('transcript_count',0), len(s.get('target',''))))[0]
  new_id=hashlib.sha1(('canonical|'+cname).encode()).hexdigest()[:12]
  cats=Counter(s.get('person_category','unknown') for s in items)
  cat=cats.most_common(1)[0][0]
  rec={'id':new_id,'slug':slugify(cname),'canonical_name':cname,'target':best['target'],'person_category':cat,'source_subject_slugs':[s['slug'] for s in items],'transcript_count':0,'qa_count':0,'source_types':{},'dataset_dir':'canonical_merge'}
  canon_records[cname]=rec
  for s in items: old_to_new[s['id']]=rec
 cleaned=[]; seen=set(); removed=Counter()
 for q in qas:
  if not qa_ok(q): removed['qa_quality_filter']+=1; continue
  rec=old_to_new.get(q['subject_id'])
  if not rec: removed['missing_subject']+=1; continue
  q=dict(q); q['original_subject_id']=q['subject_id']; q['original_subject_slug']=q['subject_slug']; q['subject_id']=rec['id']; q['subject_slug']=rec['slug']; q['target']=rec['target']; q['person_category']=rec['person_category']
  key=hashlib.sha1((q['subject_id']+'|'+q['question'].lower()+'|'+q['answer'].lower()).encode('utf-8','ignore')).hexdigest()
  if key in seen: removed['duplicate_qa']+=1; continue
  seen.add(key); cleaned.append(q)
 valid_subject_ids={q['subject_id'] for q in cleaned}; valid_transcript_ids={q['transcript_id'] for q in cleaned}
 new_trans=[]; seen_t=set()
 for t in transcripts:
  rec=old_to_new.get(t['subject_id'])
  if not rec or t['id'] not in valid_transcript_ids: continue
  nt=dict(t); nt['original_subject_id']=nt['subject_id']; nt['original_subject_slug']=nt['subject_slug']; nt['subject_id']=rec['id']; nt['subject_slug']=rec['slug']; nt['target']=rec['target']; nt['person_category']=rec['person_category']
  if nt['id'] in seen_t: continue
  seen_t.add(nt['id']); new_trans.append(nt)
 trans_count=Counter(t['subject_id'] for t in new_trans); qa_count=Counter(q['subject_id'] for q in cleaned)
 final_subjects=[]
 for rec in canon_records.values():
  if rec['id'] not in valid_subject_ids: continue
  rec=dict(rec); rec['transcript_count']=trans_count[rec['id']]; rec['qa_count']=qa_count[rec['id']]
  st=Counter(t.get('source_type','') for t in new_trans if t['subject_id']==rec['id']); rec['source_types']=dict(st)
  final_subjects.append(rec)
 final_subjects=sorted(final_subjects,key=lambda s:s['slug'])
 train=[q for q in cleaned if q['split']=='train']; test=[q for q in cleaned if q['split']=='test']
 write_jsonl(out/'subjects.jsonl',final_subjects); write_jsonl(out/'transcripts.jsonl',new_trans); write_jsonl(out/'qa_all.jsonl',cleaned); write_jsonl(out/'qa_train.jsonl',train); write_jsonl(out/'qa_test.jsonl',test)
 split=Counter(t['split'] for t in new_trans); qsplit=Counter(q['split'] for q in cleaned)
 stats={'source_dir':str(src),'canonical_merge':True,'subject_count':len(final_subjects),'transcript_count':len(new_trans),'train_transcript_count':split.get('train',0),'test_transcript_count':split.get('test',0),'qa_count':len(cleaned),'train_qa_count':qsplit.get('train',0),'test_qa_count':qsplit.get('test',0),'avg_transcripts_per_subject':round(len(new_trans)/max(1,len(final_subjects)),2),'avg_qa_per_subject':round(len(cleaned)/max(1,len(final_subjects)),2),'avg_qa_per_transcript':round(len(cleaned)/max(1,len(new_trans)),2),'subjects_with_ge_2_transcripts':sum(1 for s in final_subjects if s['transcript_count']>=2),'subjects_with_ge_5_transcripts':sum(1 for s in final_subjects if s['transcript_count']>=5),'category_subject_counts':dict(Counter(s['person_category'] for s in final_subjects)),'category_transcript_counts':dict(Counter(t['person_category'] for t in new_trans)),'category_qa_counts':dict(Counter(q['person_category'] for q in cleaned)),'removed':dict(removed),'coverage_vs_interviewsim_percent':{'subjects':round(100*len(final_subjects)/1000,2),'transcripts':round(100*len(new_trans)/23536,2),'qa_pairs':round(100*len(cleaned)/671424,2)}}
 (out/'dataset_card.json').write_text(json.dumps(stats,indent=2,ensure_ascii=False),encoding='utf-8')
 md=['# Canonical Clean InterviewSim-Style Dataset','',f"Subjects: {stats['subject_count']}",f"Transcripts: {stats['transcript_count']}",f"Q&A pairs: {stats['qa_count']}",f"Avg transcripts/person: {stats['avg_transcripts_per_subject']}",f"Subjects >=2 transcripts: {stats['subjects_with_ge_2_transcripts']}",f"Subjects >=5 transcripts: {stats['subjects_with_ge_5_transcripts']}",f"Train/test Q&A: {stats['train_qa_count']} / {stats['test_qa_count']}",'','## Category Subjects']
 for k,v in sorted(stats['category_subject_counts'].items()): md.append(f'- {k}: {v}')
 md+=['','## Removed']
 for k,v in stats['removed'].items(): md.append(f'- {k}: {v}')
 (out/'README.md').write_text('\n'.join(md)+'\n',encoding='utf-8')
 print(json.dumps(stats,indent=2,ensure_ascii=False))
if __name__=='__main__': main()
