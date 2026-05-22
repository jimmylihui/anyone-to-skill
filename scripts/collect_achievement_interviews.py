#!/usr/bin/env python3
"""Collect Academy of Achievement interview transcripts as per-person datasets."""
from __future__ import annotations

import argparse, json, re, time
from datetime import datetime
from pathlib import Path
from urllib.parse import urljoin

import requests
from bs4 import BeautifulSoup

SESSION=requests.Session()
SESSION.headers.update({'User-Agent':'Mozilla/5.0 (compatible; InterviewDatasetBuilder/1.0)'})

SKIP_SUBSTRINGS=['/category', '/our-history', '/the-summit']

def norm_ws(s): return re.sub(r'\s+',' ',s).strip()
def slugify(s):
    s=s.lower().replace('’','').replace("'",'')
    s=re.sub(r'[^a-z0-9]+','-',s).strip('-')
    return s[:90]
def safe_name(s): return re.sub(r'[^A-Za-z0-9._-]+','_',s)[:90].strip('_')
def fetch(url):
    r=SESSION.get(url,timeout=35)
    r.raise_for_status()
    return r.text

def discover(limit):
    html=fetch('https://achievement.org/achiever/')
    soup=BeautifulSoup(html,'html.parser')
    seen=[]; urls=set()
    for a in soup.find_all('a',href=True):
        href=urljoin('https://achievement.org',a['href'])
        if '/achiever/' not in href: continue
        if any(x in href for x in SKIP_SUBSTRINGS): continue
        txt=norm_ws(a.get_text(' ',strip=True))
        if not txt or txt.lower() in {'our members','member interviews','all achievers','view the full list of achievers'}: continue
        # Keep short link labels from the full achiever list.
        if len(txt)>90 or len(txt.split())>8: continue
        href=href.split('#')[0].rstrip('/')+'/'
        if href not in urls:
            urls.add(href); seen.append({'name':txt,'url':href})
        if limit and len(seen)>=limit: break
    return seen

def category_for(name,text):
    t=(name+' '+text[:4000]).lower()
    if any(k in t for k in ['president','prime minister','senator','justice','judge','general ','admiral','secretary of state','civil rights','mayor','archbishop','political','public service','king ','queen ']):
        return 'Public Service & Social Influence'
    if any(k in t for k in ['athlete','football','basketball','baseball','tennis','golf','gymnast','olympic','coach','boxing','swimmer','skater','sports']):
        return 'Sports'
    if any(k in t for k in ['ph.d','scientist','physicist','chemist','biologist','medicine','m.d.','mathematician','nobel prize in physiology','computer scientist','inventor','science','exploration','astronaut','astronomer']):
        return 'Science & Academia'
    if any(k in t for k in ['founder','ceo','chairman','investor','business','entrepreneur','capital','technology','software','internet','venture']):
        return 'Business & Technology'
    if any(k in t for k in ['actor','actress','film','director','screenwriter','television','producer','hollywood','theater','playwright']):
        return 'Film & Television'
    if any(k in t for k in ['singer','musician','composer','jazz','songwriter','conductor','pianist','guitarist','music']):
        return 'Music'
    if any(k in t for k in ['journalist','editor','correspondent','newspaper','media','photographer']):
        return 'Media & Internet'
    return 'Arts & Culture'

def parse_page(item):
    html=fetch(item['url'])
    soup=BeautifulSoup(html,'html.parser')
    title=norm_ws(soup.find('title').get_text(' ',strip=True)) if soup.find('title') else item['name']
    h1=[norm_ws(h.get_text(' ',strip=True)) for h in soup.find_all('h1')]
    name=item['name']
    for h in h1:
        if h and h.lower() not in {'all achievers'} and len(h)<90:
            name=h; break
    for tag in soup(['script','style','nav','footer','header','aside','form']): tag.decompose()
    lines=[norm_ws(x) for x in soup.get_text('\n',strip=True).split('\n')]
    lines=[x for x in lines if x]
    # Start at the person's page title and keep the transcript/profile; remove repeated all-achiever list when possible.
    start=0
    for i,line in enumerate(lines):
        if line==name:
            start=i; break
    lines=lines[start:]
    # Trim recommendation/list tail.
    stop=len(lines)
    for i,line in enumerate(lines):
        if 'If you are inspired by this achiever' in line or line=='View the full list of achievers':
            stop=i; break
    text='\n'.join(lines[:stop])
    dates=re.findall(r'(January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{1,2},\s+\d{4}', text)
    y=re.findall(r'\b(19\d{2}|20\d{2})\b', text[:2500])
    date=(y[-1]+'0101') if y else '19000101'
    return name,title,date,text,category_for(name,text)

def write_jsonl(path,rows):
    path.write_text('\n'.join(json.dumps(r,ensure_ascii=False) for r in rows)+('\n' if rows else ''),encoding='utf-8')

def collect(item,out_root,min_chars):
    name,title,date,text,cat=parse_page(item)
    if len(text)<min_chars or ':' not in text:
        return False, f'too_short_or_unstructured {name} {len(text)}'
    slug=slugify(name)+'-achievement'
    base=out_root/slug; raw=base/'raw_sources'; raw.mkdir(parents=True,exist_ok=True)
    txt=raw/f'01_{date}_{safe_name(name)}_Academy_of_Achievement.txt'
    txt.write_text(text,encoding='utf-8')
    rec={'date':date,'title':title,'url':item['url'],'type':'html','source_type':'academy_of_achievement_interview','person_category':cat,'target':name,'text_file':str(txt),'transcript_chars':len(text)}
    write_jsonl(base/'all_sources.jsonl',[rec]); write_jsonl(base/'train.jsonl',[rec]); write_jsonl(base/'test.jsonl',[])
    (base/'train_corpus.txt').write_text(f"# {title}\nDate: {date}\nURL: {item['url']}\n\n{text}\n",encoding='utf-8')
    (base/'test_corpus.txt').write_text('',encoding='utf-8')
    (base/'errors.json').write_text('[]\n',encoding='utf-8')
    meta={'target':name,'slug':slug,'created_at':datetime.now().isoformat(),'unit':'web_transcript_document','source_count':1,'train_count':1,'test_count':0,'train_chars':len(text),'test_chars':0,'person_category':cat,'split_policy':'Single Academy of Achievement transcript; train only until more temporal sources are collected'}
    (base/'metadata.json').write_text(json.dumps(meta,indent=2,ensure_ascii=False),encoding='utf-8')
    (base/'README.md').write_text(f'# {name} Academy of Achievement dataset\n\nCategory: {cat}\nSources: 1\n',encoding='utf-8')
    return True, slug

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--out-root',default='datasets'); ap.add_argument('--limit',type=int,default=260); ap.add_argument('--sleep',type=float,default=0.08); ap.add_argument('--min-chars',type=int,default=2200)
    args=ap.parse_args(); out_root=Path(args.out_root)
    items=discover(args.limit)
    ok=[]; errors=[]
    for i,item in enumerate(items,1):
        print(f"[achievement] {i}/{len(items)} {item['name']}", flush=True)
        try:
            success,msg=collect(item,out_root,args.min_chars)
            (ok if success else errors).append(msg)
            if not success: print(' skip',msg,flush=True)
        except Exception as exc:
            errors.append(f"{item['name']}: {repr(exc)}"); print(' error',errors[-1],flush=True)
        time.sleep(args.sleep)
    manifest=[{**x,'source_type':'academy_of_achievement_interview'} for x in items]
    (out_root/'sources'/'academy-of-achievement.json').write_text(json.dumps(manifest,indent=2,ensure_ascii=False),encoding='utf-8')
    print(json.dumps({'candidates':len(items),'collected':len(ok),'errors':errors[:30]},indent=2,ensure_ascii=False),flush=True)

if __name__=='__main__': main()
