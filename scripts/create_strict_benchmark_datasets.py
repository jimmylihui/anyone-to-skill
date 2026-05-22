#!/usr/bin/env python3
from __future__ import annotations
import argparse, json, re, hashlib, random
from pathlib import Path
from collections import Counter, defaultdict

INTERVIEWSIM_REF={'subjects':1000,'transcripts':23536,'qa_pairs':671424}
BOILERPLATE_RE=re.compile(r'(asap\s+sports|subscribe\s+to|copyright|all\s+rights\s+reserved|click\s+to\s+go\s+to|view\s+our\s+e-?brochure|skip\s+navigation)', re.I)

def read_jsonl(p):
    return [json.loads(l) for l in Path(p).read_text(errors='ignore').splitlines() if l.strip()]

def write_jsonl(p, rows):
    p=Path(p); p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text('\n'.join(json.dumps(r, ensure_ascii=False) for r in rows)+('\n' if rows else ''), encoding='utf-8')

def slugify(s):
    s=re.sub(r'[^a-z0-9]+','-',(s or '').lower()).strip('-')
    return s or 'unknown'

def canon_name(s):
    s=(s or '').lower()
    s=re.sub(r'[^a-z0-9]+',' ',s)
    return re.sub(r'\s+',' ',s).strip()

def norm_url(u):
    return re.sub(r'#.*$','',u or '').strip().lower()

def stats(subjects, transcripts, qas, removed, source_dir, balanced=False):
    split=Counter(t.get('split') for t in transcripts)
    qsplit=Counter(q.get('split') for q in qas)
    return {
        'source_dir': source_dir,
        'strict_clean': True,
        'balanced_benchmark': balanced,
        'subject_count': len(subjects),
        'transcript_count': len(transcripts),
        'train_transcript_count': split.get('train',0),
        'test_transcript_count': split.get('test',0),
        'qa_count': len(qas),
        'train_qa_count': qsplit.get('train',0),
        'test_qa_count': qsplit.get('test',0),
        'avg_transcripts_per_subject': round(len(transcripts)/max(1,len(subjects)),2),
        'avg_qa_per_subject': round(len(qas)/max(1,len(subjects)),2),
        'avg_qa_per_transcript': round(len(qas)/max(1,len(transcripts)),2),
        'subjects_with_ge_2_transcripts': sum(1 for s in subjects if s.get('transcript_count',0)>=2),
        'subjects_with_ge_5_transcripts': sum(1 for s in subjects if s.get('transcript_count',0)>=5),
        'category_subject_counts': dict(Counter(s.get('person_category') for s in subjects)),
        'category_transcript_counts': dict(Counter(t.get('person_category') for t in transcripts)),
        'category_qa_counts': dict(Counter(q.get('person_category') for q in qas)),
        'source_type_counts': dict(Counter(t.get('source_type') for t in transcripts)),
        'removed': dict(removed),
        'coverage_vs_interviewsim_percent': {
            'subjects': round(100*len(subjects)/INTERVIEWSIM_REF['subjects'],2),
            'transcripts': round(100*len(transcripts)/INTERVIEWSIM_REF['transcripts'],2),
            'qa_pairs': round(100*len(qas)/INTERVIEWSIM_REF['qa_pairs'],2),
        }
    }

def rebuild_subjects(subjects0, transcripts, qas):
    trans_count=Counter(t['subject_id'] for t in transcripts)
    qa_count=Counter(q['subject_id'] for q in qas)
    st_by_sub=defaultdict(Counter)
    for t in transcripts: st_by_sub[t['subject_id']][t.get('source_type','')]+=1
    q_subjects={q['subject_id'] for q in qas}
    out=[]
    byid={s['id']:s for s in subjects0}
    for sid in sorted(q_subjects, key=lambda x: (byid.get(x,{}).get('slug') or byid.get(x,{}).get('target') or x)):
        s=dict(byid.get(sid, {'id':sid}))
        if not s.get('slug'): s['slug']=slugify(s.get('target') or s.get('canonical_name') or sid)
        if not s.get('canonical_name'): s['canonical_name']=canon_name(s.get('target') or s['slug'])
        s['transcript_count']=trans_count[sid]
        s['qa_count']=qa_count[sid]
        s['source_types']=dict(st_by_sub[sid])
        out.append(s)
    return out

def write_dataset(out, subjects, transcripts, qas, removed, source_dir, balanced=False):
    out=Path(out); out.mkdir(parents=True, exist_ok=True)
    subjects=rebuild_subjects(subjects, transcripts, qas)
    qas=sorted(qas, key=lambda q:(q.get('subject_slug',''), q.get('date',''), q.get('id','')))
    transcripts=sorted(transcripts, key=lambda t:(t.get('subject_slug',''), t.get('date',''), t.get('id','')))
    write_jsonl(out/'subjects.jsonl', subjects)
    write_jsonl(out/'transcripts.jsonl', transcripts)
    write_jsonl(out/'qa_all.jsonl', qas)
    write_jsonl(out/'qa_train.jsonl', [q for q in qas if q.get('split')=='train'])
    write_jsonl(out/'qa_test.jsonl', [q for q in qas if q.get('split')=='test'])
    card=stats(subjects, transcripts, qas, removed, source_dir, balanced)
    (out/'dataset_card.json').write_text(json.dumps(card, indent=2, ensure_ascii=False), encoding='utf-8')
    md=['# Strict Benchmark Dataset' if not balanced else '# Balanced Benchmark Dataset','']
    for k in ['subject_count','transcript_count','qa_count','avg_transcripts_per_subject','avg_qa_per_subject','coverage_vs_interviewsim_percent']:
        md.append(f'- {k}: {card[k]}')
    md += ['', '## Category Transcript Counts']
    for k,v in sorted(card['category_transcript_counts'].items(), key=lambda x:x[0] or ''): md.append(f'- {k}: {v}')
    md += ['', '## Removed']
    for k,v in sorted(card['removed'].items()): md.append(f'- {k}: {v}')
    (out/'README.md').write_text('\n'.join(md)+'\n', encoding='utf-8')
    return card

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--input', default='datasets/interviewsim_style_clean_canonical')
    ap.add_argument('--strict-output', default='datasets/interviewsim_style_strict_clean')
    ap.add_argument('--balanced-output', default='datasets/interviewsim_style_balanced_benchmark')
    ap.add_argument('--sample-size', type=int, default=200)
    args=ap.parse_args()
    src=Path(args.input)
    subjects=read_jsonl(src/'subjects.jsonl')
    transcripts=read_jsonl(src/'transcripts.jsonl')
    qas=read_jsonl(src/'qa_all.jsonl')
    removed=Counter()

    # Fix subject metadata first.
    for s in subjects:
        if not s.get('slug'):
            s['slug']=slugify(s.get('target') or s.get('canonical_name') or s.get('id'))
            removed['fixed_blank_subject_slug']+=1
        if not s.get('canonical_name'):
            s['canonical_name']=canon_name(s.get('target') or s.get('slug'))
            removed['fixed_blank_canonical_name']+=1

    q_by_tid=Counter(q['transcript_id'] for q in qas)
    # Global URL dedupe: keep the transcript with the most extracted Q&A, then longest text.
    best_by_url={}
    for t in transcripts:
        u=norm_url(t.get('url'))
        score=(q_by_tid[t['id']], t.get('char_count',0), t.get('word_count',0))
        if not u:
            best_by_url[t['id']]=t['id']; continue
        if u not in best_by_url or score > best_by_url[u][0]:
            best_by_url[u]=(score,t['id'])
    keep_tids=set()
    seen_url=set()
    for t in transcripts:
        u=norm_url(t.get('url'))
        if not u:
            keep_tids.add(t['id']); continue
        chosen=best_by_url[u][1]
        if t['id']==chosen:
            keep_tids.add(t['id'])
            seen_url.add(u)
        else:
            removed['duplicate_transcript_url']+=1
    transcripts=[t for t in transcripts if t['id'] in keep_tids]

    strict_q=[]
    for q in qas:
        if q['transcript_id'] not in keep_tids:
            removed['qa_removed_with_duplicate_url_transcript']+=1; continue
        blob=(q.get('question','')+' '+q.get('answer',''))
        if BOILERPLATE_RE.search(blob):
            removed['qa_boilerplate_filter']+=1; continue
        strict_q.append(q)
    valid_tids={q['transcript_id'] for q in strict_q}
    transcripts=[t for t in transcripts if t['id'] in valid_tids]
    strict_subjects=rebuild_subjects(subjects, transcripts, strict_q)
    strict_card=write_dataset(args.strict_output, strict_subjects, transcripts, strict_q, removed, str(src), balanced=False)

    # Balanced benchmark: keep all scarce categories, cap Sports so it cannot dominate, and cap each person near InterviewSim avg.
    by_cat=defaultdict(list)
    for t in transcripts: by_cat[t.get('person_category')].append(t)
    non_sports=sum(len(v) for k,v in by_cat.items() if k!='Sports')
    sports_cap=non_sports  # keep Sports near 50% of the balanced benchmark instead of 90%+.
    per_person_cap=30
    per_person_test_cap=6
    balanced_t=[]
    for cat,items in by_cat.items():
        items=sorted(items, key=lambda t:(t.get('subject_slug',''), t.get('date',''), t.get('id','')))
        per_sub=defaultdict(list)
        for t in items: per_sub[t['subject_id']].append(t)
        selected=[]
        for sid,ts in per_sub.items():
            train_ts=[t for t in ts if t.get('split')=='train']
            test_ts=[t for t in ts if t.get('split')=='test']
            # Preserve evaluation material while keeping each person near the InterviewSim average.
            chosen=test_ts[:per_person_test_cap] + train_ts[:max(0, per_person_cap-per_person_test_cap)]
            if len(chosen)<per_person_cap:
                chosen_ids={t['id'] for t in chosen}
                chosen.extend([t for t in ts if t['id'] not in chosen_ids][:per_person_cap-len(chosen)])
            selected.extend(chosen)
        if cat=='Sports' and len(selected)>sports_cap:
            # Round-robin by subject for sports diversity.
            rr=[]; sel_by_sub=defaultdict(list)
            for t in selected: sel_by_sub[t['subject_id']].append(t)
            buckets={sid:list(ts) for sid,ts in sel_by_sub.items()}
            while len(rr)<sports_cap and any(buckets.values()):
                for sid in sorted(buckets):
                    if buckets[sid] and len(rr)<sports_cap: rr.append(buckets[sid].pop(0))
            selected=rr
        balanced_t.extend(selected)
    balanced_tids={t['id'] for t in balanced_t}
    balanced_q=[q for q in strict_q if q['transcript_id'] in balanced_tids]
    bal_removed=Counter(removed)
    bal_removed['transcripts_removed_by_balancing']=len(transcripts)-len(balanced_t)
    bal_removed['qa_removed_by_balancing']=len(strict_q)-len(balanced_q)
    balanced_subjects=rebuild_subjects(strict_subjects, balanced_t, balanced_q)
    bal_card=write_dataset(args.balanced_output, balanced_subjects, balanced_t, balanced_q, bal_removed, str(src), balanced=True)

    # Human/LLM audit sample from strict test Q&A, stratified as much as possible by category/method.
    rng=random.Random(57095)
    qa_for_sample=[q for q in strict_q if q.get('split')=='test'] or strict_q
    buckets=defaultdict(list)
    for q in qa_for_sample:
        buckets[(q.get('person_category'), q.get('extraction_method'))].append(q)
    sample=[]
    for key,items in buckets.items():
        rng.shuffle(items)
        sample.extend(items[:max(1, args.sample_size//max(1,len(buckets)))])
    if len(sample)<args.sample_size:
        rest=[q for q in qa_for_sample if q not in sample]
        rng.shuffle(rest); sample.extend(rest[:args.sample_size-len(sample)])
    sample=sample[:args.sample_size]
    audit=[]
    for q in sample:
        audit.append({
            'id': q['id'], 'subject_slug': q.get('subject_slug'), 'target': q.get('target'), 'category': q.get('person_category'),
            'split': q.get('split'), 'date': q.get('date'), 'url': q.get('url'), 'extraction_method': q.get('extraction_method'),
            'question': q.get('question'), 'answer': q.get('answer'),
            'target_speaker_correct': '', 'notes': ''
        })
    write_jsonl(Path(args.strict_output)/'manual_audit_sample_200.jsonl', audit)

    summary={'strict': strict_card, 'balanced': bal_card, 'audit_sample': str(Path(args.strict_output)/'manual_audit_sample_200.jsonl')}
    print(json.dumps(summary, indent=2, ensure_ascii=False))

if __name__=='__main__': main()
