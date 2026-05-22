#!/usr/bin/env python3
from __future__ import annotations
import json,re,time,subprocess
from pathlib import Path
from urllib.parse import urljoin
import requests
from bs4 import BeautifulSoup

SESSION=requests.Session(); SESSION.headers.update({'User-Agent':'Mozilla/5.0 (compatible; InterviewDatasetBuilder/1.0)'})
CATEGORY_MAP={'Physics':'Science & Academia','Chemistry':'Science & Academia','Physiology or Medicine':'Science & Academia','Economic Sciences':'Business & Technology','Literature':'Arts & Culture','Peace':'Public Service & Social Influence'}

def canon(s):
 s=s.lower(); s=re.sub(r'\b(sir|dame|lord|general|admiral|lt\.|congressman|dr\.)\b','',s)
 s=re.sub(r'\b(ph\.?d\.?|m\.?d\.?|sc\.?d\.?|m\.?sc\.?|jr\.?|sr\.?)\b','',s)
 s=re.sub(r'[^a-z0-9]+',' ',s); return re.sub(r'\s+',' ',s).strip()
def slugify(s): return re.sub(r'[^a-z0-9]+','-',s.lower()).strip('-')[:80]
def fetch(url):
 r=SESSION.get(url,timeout=30); r.raise_for_status(); return r.text
def page_text_len(url):
 html=fetch(url); soup=BeautifulSoup(html,'html.parser')
 for tag in soup(['script','style','nav','footer','header','aside','form']): tag.decompose()
 txt=' '.join(soup.get_text(' ',strip=True).split())
 return len(txt), txt[:500]
def discover_interviews(facts_url):
 html=fetch(facts_url); soup=BeautifulSoup(html,'html.parser')
 candidates=[]; seen=set()
 def add(url,title):
  url=urljoin(facts_url,url).split('#')[0]
  if not url.startswith('https://www.nobelprize.org/'): return
  low=url.lower()
  if 'facebook.com' in low or 'twitter.com' in low or 'linkedin.com' in low: return
  if url in seen: return
  seen.add(url); candidates.append({'title':title or 'Nobel Prize interview','url':url})
 for a in soup.find_all('a',href=True):
  text=' '.join(a.get_text(' ',strip=True).split())
  low=(a['href']+' '+text).lower()
  if 'interview' in low: add(a['href'], text)
 std=facts_url.replace('/facts/','/interview/')
 add(std,'Nobel Prize interview')
 # Drill into overview pages to find Read the interview / transcript pages.
 out=[]; out_seen=set()
 for item in list(candidates):
  try:
   html2=fetch(item['url']); soup2=BeautifulSoup(html2,'html.parser')
  except Exception:
   continue
  added_deep=False
  for a in soup2.find_all('a',href=True):
   text=' '.join(a.get_text(' ',strip=True).split())
   low=(a['href']+' '+text).lower()
   if 'interview-transcript' in low or text.lower()=='read the interview' or 'telephone-interview' in low:
    url=urljoin(item['url'],a['href']).split('#')[0]
    if url not in out_seen:
     out_seen.add(url); out.append({'title':text or item['title'], 'url':url}); added_deep=True
  # Some older pages contain the transcript directly.
  if not added_deep and ('interview transcript' in soup2.get_text(' ',strip=True).lower() or '/interview/' in item['url']):
   if item['url'] not in out_seen:
    out_seen.add(item['url']); out.append(item)
 return out

def main():
 base=Path('datasets/interviewsim_style_clean')
 subjects=[json.loads(l) for l in (base/'subjects.jsonl').open()]
 existing={canon(s['target']):s for s in subjects}
 laureates=[]; offset=0
 while True:
  url=f'https://api.nobelprize.org/2.1/laureates?limit=200&offset={offset}'
  data=SESSION.get(url,timeout=30).json().get('laureates',[])
  if not data: break
  laureates.extend(data); offset+=len(data)
  if len(data)<200: break
 print('[nobel] laureates',len(laureates),flush=True)
 made=[]; skipped=[]
 for l in laureates:
  name=(l.get('fullName') or l.get('knownName') or {}).get('en','')
  c=canon(name)
  if c not in existing: continue
  subj=existing[c]
  prizes=l.get('nobelPrizes') or []
  links=[]; cat=subj.get('person_category','Science & Academia')
  for pr in prizes:
   cat=CATEGORY_MAP.get((pr.get('category') or {}).get('en',''),cat)
   for link in pr.get('links') or []:
    if 'external' in (link.get('rel') or '') and 'facts' in ' '.join(link.get('class') or []):
     try:
      links.extend(discover_interviews(link['href']))
     except Exception as exc:
      skipped.append({'name':name,'facts':link.get('href'),'error':repr(exc)})
     time.sleep(0.1)
  # Deduplicate and keep transcript-like pages with enough text.
  rows=[]; seen=set()
  for item in links:
   url=item['url']
   if url in seen: continue
   seen.add(url)
   try:
    n, preview=page_text_len(url)
   except Exception as exc:
    skipped.append({'name':name,'url':url,'error':repr(exc)}); continue
   if n<1200: continue
   m=re.search(r'/prizes/[^/]+/(\d{4})/', url); date=(m.group(1)+'0101') if m else '20000101'
   rows.append({'date':date,'title':(item['title'] or f'{name} Nobel interview')[:180],'url':url,'type':'html','target':subj['target'],'person_category':cat,'source_type':'nobel_prize_interview'})
  if not rows: continue
  src=Path('datasets/sources')/(slugify(subj['target'])+'-nobel-extra.json')
  src.write_text(json.dumps(rows,indent=2,ensure_ascii=False),encoding='utf-8')
  slug=slugify(subj['target'])+'-nobel-extra'
  print('[collect]',subj['target'],len(rows),flush=True)
  cmd=['python','scripts/collect_web_interviewsim.py','--target',subj['target'],'--slug',slug,'--sources-json',str(src),'--out-root','datasets','--min-chars','1200']
  res=subprocess.run(cmd,text=True,capture_output=True,timeout=180)
  print(res.stdout[-800:],flush=True)
  if res.returncode!=0: print('[collect-error]',res.stderr[-800:],flush=True)
  made.append({'target':subj['target'],'slug':slug,'sources':len(rows),'returncode':res.returncode})
 (Path('datasets')/'nobel_extra_collection_summary.json').write_text(json.dumps({'made':made,'skipped':skipped[:100]},indent=2,ensure_ascii=False),encoding='utf-8')
 print(json.dumps({'made':len(made),'skipped':len(skipped)},indent=2),flush=True)
if __name__=='__main__': main()
