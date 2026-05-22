#!/usr/bin/env python3
from __future__ import annotations
import argparse, json, random, re
from pathlib import Path
from collections import defaultdict


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text(encoding='utf-8').splitlines() if l.strip()]


def slugify(text: str) -> str:
    return re.sub(r'[^a-zA-Z0-9]+','-',(text or 'subject').lower()).strip('-') or 'subject'


def format_qa(rows: list[dict], max_chars: int) -> str:
    parts=[]
    for i,r in enumerate(rows,1):
        parts.append(f"Example {i}\nQ: {r['question']}\nA: {r['answer']}")
    text='\n\n---\n\n'.join(parts)
    if len(text)>max_chars:
        text=text[:max_chars]+'\n\n[TRUNCATED]'
    return text


def prompt_for(target: str, train_rows: list[dict], max_chars: int) -> str:
    return f"""You are a skill distillation model.

Input: interview Q&A examples from one person.
Task: write a compact SKILL.md that captures the person's stable persona, communication style, mental models, decision heuristics, values, uncertainty patterns, and response boundaries.
Important:
- Do not write a factual biography.
- Do not include event-specific facts unless they reveal stable style or mental models.
- Do not use outside knowledge.
- Output only SKILL.md.

Target person: {target}

Training interview Q&A:
{format_qa(train_rows, max_chars)}

Now write the SKILL.md."""


def main() -> None:
    ap=argparse.ArgumentParser()
    ap.add_argument('--dataset', type=Path, required=True)
    ap.add_argument('--train-file', default='qa_train_nonknowledge_style_clean_postmin10.jsonl')
    ap.add_argument('--test-file', default='qa_test_nonknowledge_style_clean_postmin10.jsonl')
    ap.add_argument('--oracle-skill-dir', default='style_clean_postmin10_testset_skills')
    ap.add_argument('--output-dir', type=Path, required=True)
    ap.add_argument('--seed', type=int, default=57095)
    ap.add_argument('--train-frac', type=float, default=0.5)
    ap.add_argument('--max-input-chars', type=int, default=50000)
    args=ap.parse_args()

    train=read_jsonl(args.dataset/args.train_file)
    test=read_jsonl(args.dataset/args.test_file)
    train_by=defaultdict(list)
    target_by={}
    for r in train:
        train_by[r['subject_id']].append(r)
        target_by.setdefault(r['subject_id'], r.get('target') or r.get('subject_slug') or r['subject_id'])
    test_subjects=sorted({r['subject_id'] for r in test})
    skill_dir=args.dataset/args.oracle_skill_dir
    examples=[]
    missing=[]
    for sid in test_subjects:
        target=target_by.get(sid)
        if not target or sid not in train_by:
            missing.append((sid,'no_train'))
            continue
        paths=list(skill_dir.glob(f'*__{sid}.md'))
        if not paths:
            missing.append((sid,'no_oracle_skill'))
            continue
        output=paths[0].read_text(encoding='utf-8', errors='replace').strip()
        examples.append({
            'subject_id':sid,
            'target':target,
            'train_qa_count':len(train_by[sid]),
            'test_qa_count':sum(1 for r in test if r['subject_id']==sid),
            'prompt':prompt_for(target, train_by[sid], args.max_input_chars),
            'completion':output,
            'oracle_skill_path':str(paths[0]),
        })
    rng=random.Random(args.seed)
    rng.shuffle(examples)
    n_train=max(1, int(round(len(examples)*args.train_frac)))
    train_ex=examples[:n_train]
    heldout_ex=examples[n_train:]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name,rows in [('train',train_ex),('heldout',heldout_ex),('all',examples)]:
        (args.output_dir/f'{name}.jsonl').write_text('\n'.join(json.dumps(r,ensure_ascii=False) for r in rows)+'\n', encoding='utf-8')
    meta={
        'dataset':str(args.dataset),
        'train_file':args.train_file,
        'test_file':args.test_file,
        'oracle_skill_dir':str(skill_dir),
        'subjects_total':len(examples),
        'subjects_train':len(train_ex),
        'subjects_heldout':len(heldout_ex),
        'missing':missing,
        'seed':args.seed,
        'train_frac':args.train_frac,
    }
    (args.output_dir/'metadata.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2)+'\n', encoding='utf-8')
    print(json.dumps(meta,ensure_ascii=False,indent=2))

if __name__=='__main__':
    main()
