#!/usr/bin/env python3
from __future__ import annotations
import argparse,json,re,subprocess,time,unicodedata
from pathlib import Path
from urllib.parse import urljoin
import requests
from bs4 import BeautifulSoup

MONTH={m:i for i,m in enumerate('January February March April May June July August September October November December'.split(),1)}
SESSION=requests.Session(); SESSION.headers.update({'User-Agent':'Mozilla/5.0 (compatible; InterviewDatasetBuilder/1.0)'})

def display_name(raw:str)->str:
    raw=re.sub(r'\s+',' ',raw).strip()
    if ',' in raw:
        last, first = [x.strip() for x in raw.split(',',1)]
        return f'{first} {last}'.strip()
    return raw

def slugify(name:str)->str:
    s=unicodedata.normalize('NFKD',name).encode('ascii','ignore').decode('ascii').lower()
    s=re.sub(r'[^a-z0-9]+','-',s).strip('-')
    return s or 'asap-person'

def parse_date(text):
    m=re.search(r'\[\s*([A-Za-z]+)\s+(\d{1,2}),\s+(\d{4})\s*\]',text)
    if not m: m=re.search(r'([A-Za-z]+)\s+(\d{1,2}),\s+(\d{4})',text)
    if not m: return '20000101'
    return f'{m.group(3)}{MONTH.get(m.group(1),1):02d}{int(m.group(2)):02d}'

def get_player_sources(name,pid,max_items):
    url=f'http://www.asapsports.com/show_player.php?id={pid}'
    html=SESSION.get(url,timeout=30).text
    soup=BeautifulSoup(html,'html.parser')
    rows=[]; seen=set()
    for a in soup.find_all('a',href=True):
        href=a['href']
        if 'show_interview.php?id=' not in href: continue
        full=urljoin('http://www.asapsports.com/',href).split('#')[0]
        if full in seen: continue
        seen.add(full)
        parent=a.parent
        block=parent.get_text(' ',strip=True) if parent else a.get_text(' ',strip=True)
        if len(block)<20:
            block=(a.find_parent('tr') or a.find_parent('li') or a.parent or a).get_text(' ',strip=True)
        date=parse_date(block)
        title=re.sub(r'\s+',' ',block).strip() or f'{name} ASAP Sports interview {date}'
        rows.append({'date':date,'title':f'{name} ASAP Sports {title}'[:180],'url':full,'person_category':'Sports','source_type':'press_conference_transcript'})
        if len(rows)>=max_items: break
    return rows

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--candidates', default='datasets/asap_high_density_candidates.partial.json')
    ap.add_argument('--top-n', type=int, default=80)
    ap.add_argument('--max-items', type=int, default=800)
    ap.add_argument('--min-count', type=int, default=80)
    args=ap.parse_args()
    candidates=json.load(open(args.candidates))
    candidates=sorted([c for c in candidates if c.get('interview_count',0)>=args.min_count], key=lambda x:x['interview_count'], reverse=True)[:args.top_n]
    summary=[]
    Path('datasets/sources').mkdir(parents=True,exist_ok=True)
    for idx,c in enumerate(candidates,1):
        name=display_name(c['name_raw'])
        slug=slugify(name)+'-asap'
        print(f'[asap-batch] {idx}/{len(candidates)} {name} pid={c["pid"]} available={c["interview_count"]}', flush=True)
        rows=get_player_sources(name,c['pid'],args.max_items)
        src=Path('datasets/sources')/(slug+'.json')
        src.write_text(json.dumps(rows,indent=2,ensure_ascii=False),encoding='utf-8')
        cmd=['python','scripts/collect_web_interviewsim.py','--target',name,'--slug',slug,'--sources-json',str(src),'--out-root','datasets','--min-chars','1000']
        try:
            res=subprocess.run(cmd,text=True,capture_output=True,timeout=1800)
            print(res.stdout[-1200:],flush=True)
            if res.returncode!=0: print('[collect-error]',res.stderr[-1000:],flush=True)
            summary.append({'slug':slug,'target':name,'pid':c['pid'],'available':c['interview_count'],'sources':len(rows),'returncode':res.returncode})
        except Exception as e:
            print('[collect-exception]',type(e).__name__,e,flush=True)
            summary.append({'slug':slug,'target':name,'pid':c['pid'],'available':c['interview_count'],'sources':len(rows),'returncode':-1,'error':str(e)})
        Path('datasets/asap_high_density_collection_summary.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False),encoding='utf-8')
        time.sleep(0.2)
    print(json.dumps(summary,indent=2,ensure_ascii=False),flush=True)
if __name__=='__main__': main()
