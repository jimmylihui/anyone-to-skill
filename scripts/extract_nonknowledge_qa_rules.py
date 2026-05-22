#!/usr/bin/env python3
from __future__ import annotations
import argparse, json, re
from pathlib import Path
from collections import Counter

def read_jsonl(p: Path):
    return [json.loads(l) for l in p.read_text(encoding='utf-8').splitlines() if l.strip()]

def write_jsonl(p: Path, rows):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text('\n'.join(json.dumps(r, ensure_ascii=False) for r in rows)+('\n' if rows else ''), encoding='utf-8')

NONK_PATTERNS = [
    (r'\bhow do you (deal|handle|cope|manage|stay|keep|prepare|approach|think about|feel)\b', 'coping/approach question'),
    (r'\bhow did you (deal|handle|cope|manage|feel|learn|change|grow)\b', 'experience/learning question'),
    (r'\bwhat (does|did) .{0,60} mean to you\b', 'meaning/value question'),
    (r'\bwhat is (your|the) (mindset|mentality|approach|philosophy|motivation|goal|dream|fear|relationship)\b', 'mindset/value question'),
    (r'\bwhat are your (thoughts|feelings|emotions|values|priorities|goals)\b', 'thoughts/values question'),
    (r'\bwhy (do|did) you (think|feel|believe|care|want|like|love|prefer)\b', 'belief/preference question'),
    (r'\bdo you (think|feel|believe|prefer|like|enjoy|worry|care)\b', 'belief/feeling question'),
    (r'\bare you (confident|nervous|proud|happy|comfortable|surprised|disappointed|worried|excited|motivated|afraid)\b', 'emotion/self-state question'),
    (r'\bwere you (confident|nervous|proud|happy|comfortable|surprised|disappointed|worried|excited|motivated|afraid)\b', 'emotion/self-state question'),
    (r'\bwhat makes you\b', 'motivation/personality question'),
    (r'\bwhat kind of person\b', 'identity/personality question'),
    (r'\bwho are you as\b', 'identity question'),
    (r'\byour identity\b|\byour personality\b|\byour character\b|\byour voice\b|\byour style\b', 'identity/style question'),
    (r'\badvice\b|\blesson\b|\blearned\b|\bmental\b|\bpressure\b|\bconfidence\b|\bmotivation\b|\bvalues\b|\bphilosophy\b', 'explicit non-knowledge keyword'),
    (r'\bhow important (is|was)\b', 'importance/value question'),
    (r'\bwhat is it like\b|\bwhat was it like\b', 'subjective experience question'),
]

KNOW_PATTERNS = [
    (r'\bwhat happened\b|\bwhat went wrong\b|\bwhat changed in the (match|set|game|round)\b', 'event reconstruction'),
    (r'\bcan you talk about (the|that|your) (match|game|set|round|point|serve|forehand|backhand|shot)\b', 'sports event/technique'),
    (r'\btalk about (the|that|your) (match|game|set|round|point|serve|forehand|backhand|shot)\b', 'sports event/technique'),
    (r'\bfirst set\b|\bsecond set\b|\bthird set\b|\bfourth set\b|\bfifth set\b|\btiebreak\b|\bbreak point\b|\bmatch point\b', 'specific match details'),
    (r'\bwhen\b|\bwhere\b|\bwho\b|\bwhich\b|\bhow many\b|\bhow much\b', 'factual wh-question'),
    (r'\bproduct\b|\bcompany\b|\bresearch\b|\bpaper\b|\bmodel\b|\bdata\b|\btechnical\b|\btechnology\b|\bpolicy\b|\belection\b|\baward\b|\bfilm\b|\balbum\b', 'domain factual topic'),
    (r'\bscore\b|\branking\b|\bseason\b|\btournament\b|\bopponent\b|\binjury\b', 'sports factual topic'),
]

NONK_RE=[(re.compile(p,re.I), reason) for p,reason in NONK_PATTERNS]
KNOW_RE=[(re.compile(p,re.I), reason) for p,reason in KNOW_PATTERNS]

def classify(row):
    q=(row.get('question') or '').strip()
    a=(row.get('answer') or '').strip()
    text=(q+' '+a[:350]).lower()
    nonk=[]; know=[]
    for rg,reason in NONK_RE:
        if rg.search(q): nonk.append(reason)
    for rg,reason in KNOW_RE:
        if rg.search(q): know.append(reason)
    # Affective answers can support non-knowledge, but question controls the label.
    affective_answer=bool(re.search(r'\b(i feel|i felt|i think|i believe|for me|to me|my mindset|my approach|pressure|confidence|motivation|learned)\b', a, re.I))
    if nonk and not know:
        return 'non_knowledge_related', 0.86, '; '.join(sorted(set(nonk))[:3])
    if nonk and know:
        # Keep subjective/mindset questions if the nonknowledge signal is explicit.
        strong=any(x in '; '.join(nonk) for x in ['mindset','meaning','identity','emotion','coping','advice','value','philosophy'])
        if strong and affective_answer:
            return 'non_knowledge_related', 0.72, 'mixed but subjective/personality-centered: '+ '; '.join(sorted(set(nonk))[:2])
        return 'knowledge_related', 0.76, 'mixed but event/factual-specific: '+ '; '.join(sorted(set(know))[:2])
    if not nonk and affective_answer and re.search(r'\bhow\b|\bwhy\b|\bwhat\b', q, re.I) and not know:
        return 'non_knowledge_related', 0.62, 'weak subjective answer signal'
    return 'knowledge_related', 0.80 if know else 0.68, '; '.join(sorted(set(know))[:3]) if know else 'default conservative factual/unclear'

def process(dataset: Path, split: str):
    rows=read_jsonl(dataset/f'qa_{split}.jsonl')
    classified=[]
    for r in rows:
        label,conf,reason=classify(r)
        x=dict(r); x['knowledge_label']=label; x['knowledge_confidence']=conf; x['knowledge_reason']=reason; x['classifier']='rules_conservative_v1'
        classified.append(x)
    nonk=[r for r in classified if r['knowledge_label']=='non_knowledge_related']
    know=[r for r in classified if r['knowledge_label']=='knowledge_related']
    write_jsonl(dataset/f'qa_{split}_knowledge_classified.jsonl', classified)
    write_jsonl(dataset/f'qa_{split}_nonknowledge.jsonl', nonk)
    write_jsonl(dataset/f'qa_{split}_knowledge.jsonl', know)
    return {'split':split,'total':len(rows),'non_knowledge_related':len(nonk),'knowledge_related':len(know),'nonknowledge_percent':round(100*len(nonk)/max(1,len(rows)),2),'classified':str(dataset/f'qa_{split}_knowledge_classified.jsonl'),'nonknowledge':str(dataset/f'qa_{split}_nonknowledge.jsonl'),'knowledge':str(dataset/f'qa_{split}_knowledge.jsonl')}

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--dataset', type=Path, required=True)
    ap.add_argument('--splits', nargs='+', default=['train','test'])
    args=ap.parse_args()
    results=[process(args.dataset, split) for split in args.splits]
    summary={'dataset':str(args.dataset),'classifier':'rules_conservative_v1','results':results}
    (args.dataset/'nonknowledge_extraction_summary.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False),encoding='utf-8')
    print(json.dumps(summary,indent=2,ensure_ascii=False))
if __name__=='__main__': main()
