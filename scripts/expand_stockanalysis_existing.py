#!/usr/bin/env python3
from __future__ import annotations
import json,re,subprocess,time
from pathlib import Path
from urllib.parse import urljoin
import requests
from bs4 import BeautifulSoup

MONTH={m:i for i,m in enumerate('Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec'.split(),1)}
SESSION=requests.Session(); SESSION.headers.update({'User-Agent':'Mozilla/5.0 (compatible; InterviewDatasetBuilder/1.0)'})

def parse_date(s):
 m=re.search(r'(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\s+(\d{1,2}),\s+(20\d{2})',s)
 if not m: return '20000101'
 return f'{m.group(3)}{MONTH[m.group(1)]:02d}{int(m.group(2)):02d}'

def get_transcripts(ticker,max_items):
 url=f'https://stockanalysis.com/stocks/{ticker}/transcripts/'
 html=SESSION.get(url,timeout=30).text
 soup=BeautifulSoup(html,'html.parser')
 rows=[]; seen=set()
 for a in soup.find_all('a',href=True):
  href=a['href']
  if f'/stocks/{ticker}/transcripts/' not in href or href.rstrip('/')==f'/stocks/{ticker}/transcripts': continue
  href=urljoin('https://stockanalysis.com',href).split('#')[0]
  if href in seen: continue
  seen.add(href)
  title=' '.join(a.get_text(' ',strip=True).split())
  # Date is usually in a nearby button/span after the link.
  parent=a.parent
  block=str(parent.parent if parent and parent.parent else parent or a)
  if len(block)<200 or not re.search(r'(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)', block):
   # Expand to li/card.
   li=a.find_parent('li')
   block=str(li) if li else block
  date=parse_date(BeautifulSoup(block,'html.parser').get_text(' ',strip=True))
  rows.append({'date':date,'title':title,'url':href})
  if len(rows)>=max_items: break
 return rows

def main():
 max_items=30
 expanded=[]
 for d in sorted(Path('datasets').iterdir()):
  if not d.is_dir() or not (d/'metadata.json').exists() or not (d/'all_sources.jsonl').exists(): continue
  rows=[json.loads(l) for l in (d/'all_sources.jsonl').read_text(errors='ignore').splitlines() if l.strip()]
  tickers=[]
  for r in rows:
   m=re.search(r'stockanalysis\.com/stocks/([^/]+)/transcripts', r.get('url',''))
   if m: tickers.append(m.group(1).lower())
  if not tickers: continue
  ticker=max(set(tickers), key=tickers.count)
  meta=json.loads((d/'metadata.json').read_text())
  target=meta.get('target') or rows[0].get('target')
  cat=meta.get('person_category') or rows[0].get('person_category') or 'Business & Technology'
  print('[stock]',d.name,target,ticker,'old',len(rows),flush=True)
  try:
   newrows=get_transcripts(ticker,max_items)
  except Exception as exc:
   print(' error list',repr(exc),flush=True); continue
  if len(newrows)<=len(rows):
   print(' skip no expansion',len(newrows),flush=True); continue
  sources=[]
  for r in newrows:
   sources.append({'date':r['date'],'title':f"{target} {r['title']} {r['date']}", 'url':r['url'], 'type':'html', 'person_category':cat, 'source_type':'stockanalysis_transcript'})
  src=Path('datasets/sources')/(d.name+'.json')
  src.write_text(json.dumps(sources,indent=2,ensure_ascii=False),encoding='utf-8')
  cmd=['python','scripts/collect_web_interviewsim.py','--target',target,'--slug',d.name,'--sources-json',str(src),'--out-root','datasets','--min-chars','2500']
  res=subprocess.run(cmd,text=True,capture_output=True,timeout=420)
  ok=res.returncode==0
  print(res.stdout[-1000:],flush=True)
  if not ok: print('[collect-error]',res.stderr[-1000:],flush=True)
  expanded.append({'slug':d.name,'target':target,'ticker':ticker,'old':len(rows),'new_manifest':len(sources),'returncode':res.returncode})
  time.sleep(0.2)
 Path('datasets/stockanalysis_expansion_summary.json').write_text(json.dumps(expanded,indent=2,ensure_ascii=False),encoding='utf-8')
 print(json.dumps({'expanded':len(expanded),'items':expanded},indent=2,ensure_ascii=False),flush=True)
if __name__=='__main__': main()
