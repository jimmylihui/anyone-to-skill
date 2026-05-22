#!/usr/bin/env python3
from __future__ import annotations
import json,re,subprocess,time
from pathlib import Path
from urllib.parse import urljoin
import requests
from bs4 import BeautifulSoup

PLAYERS={
 'serena-williams-asap':('Serena Williams','11584'),
 'roger-federer-asap':('Roger Federer','10440'),
 'naomi-osaka-asap':('Naomi Osaka','29753'),
 'tiger-woods-asap':('Tiger Woods','10085'),
}
MONTH={m:i for i,m in enumerate('January February March April May June July August September October November December'.split(),1)}
SESSION=requests.Session(); SESSION.headers.update({'User-Agent':'Mozilla/5.0 (compatible; InterviewDatasetBuilder/1.0)'})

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
  title=re.sub(r'\s+',' ',block).strip()
  if not title or title==date: title=f'{name} ASAP Sports interview {date}'
  rows.append({'date':date,'title':f'{name} ASAP Sports {title}'[:180],'url':full,'person_category':'Sports','source_type':'press_conference_transcript'})
  if len(rows)>=max_items: break
 return rows

def main():
 max_items=500; summary=[]
 for slug,(name,pid) in PLAYERS.items():
  print('[asap]',name,pid,flush=True)
  rows=get_player_sources(name,pid,max_items)
  print(' sources',len(rows),flush=True)
  src=Path('datasets/sources')/(slug+'.json')
  src.write_text(json.dumps(rows,indent=2,ensure_ascii=False),encoding='utf-8')
  cmd=['python','scripts/collect_web_interviewsim.py','--target',name,'--slug',slug,'--sources-json',str(src),'--out-root','datasets','--min-chars','1000']
  res=subprocess.run(cmd,text=True,capture_output=True,timeout=900)
  print(res.stdout[-1200:],flush=True)
  if res.returncode!=0: print('[collect-error]',res.stderr[-1000:],flush=True)
  summary.append({'slug':slug,'target':name,'sources':len(rows),'returncode':res.returncode})
  time.sleep(0.3)
 Path('datasets/asap_expansion_summary.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False),encoding='utf-8')
 print(json.dumps(summary,indent=2,ensure_ascii=False),flush=True)
if __name__=='__main__': main()
