#!/usr/bin/env python3
from __future__ import annotations
import argparse, json, re, time, urllib.parse
from pathlib import Path
import requests
from bs4 import BeautifulSoup

QUERY_TEMPLATES = [
    'site:cnbc.com "CNBC Transcript" "{name}"',
    'site:lexfridman.com "{name}" transcript',
    'site:singjupost.com "{name}" transcript',
    'site:ted.com "{name}" transcript',
    'site:80000hours.org/podcast/episodes "{name}" transcript',
    'site:nobelprize.org "{name}" transcript',
    'site:ecorner.stanford.edu "{name}" transcript pdf',
    'site:mastersofscale.com "{name}" transcript pdf',
    'site:possible.fm/podcasts "{name}" transcript',
    'site:hbr.org/podcast "{name}" transcript',
    'site:mckinsey.com "{name}" podcast transcript',
    'site:weforum.org/podcasts "{name}" transcript',
    'site:carnegiecouncil.org "{name}" transcript',
    'site:theverge.com "{name}" interview decoder',
]

GOOD_DOMAINS = (
    'cnbc.com', 'lexfridman.com', 'singjupost.com', 'ted.com', '80000hours.org',
    'nobelprize.org', 'ecorner.stanford.edu', 'stvp.stanford.edu', 'mastersofscale.com',
    'possible.fm', 'hbr.org', 'mckinsey.com', 'weforum.org', 'carnegiecouncil.org',
    'theverge.com', 'rev.com', 'sanalabs.com', 'futureoflife.org', 'preposterousuniverse.com',
    'economicclub.org', 'econclubny.org', 'blackrock.com', 'broadwayworld.com'
)

BAD_EXT = ('.jpg', '.jpeg', '.png', '.gif', '.svg', '.mp4', '.mp3')


def slugify(name: str) -> str:
    return re.sub(r'[^a-z0-9]+', '-', name.lower()).strip('-')


def ddg_search(query: str, max_results: int) -> list[dict]:
    url = 'https://duckduckgo.com/html/?' + urllib.parse.urlencode({'q': query})
    resp = requests.get(url, headers={'User-Agent': 'Mozilla/5.0'}, timeout=25)
    resp.raise_for_status()
    soup = BeautifulSoup(resp.text, 'html.parser')
    out = []
    for a in soup.select('a.result__a'):
        href = a.get('href') or ''
        title = a.get_text(' ', strip=True)
        if 'uddg=' in href:
            qs = urllib.parse.parse_qs(urllib.parse.urlparse(href).query)
            href = qs.get('uddg', [href])[0]
        href = urllib.parse.unquote(href)
        if not href.startswith('http'):
            continue
        if any(href.lower().split('?')[0].endswith(ext) for ext in BAD_EXT):
            continue
        host = urllib.parse.urlparse(href).netloc.lower().replace('www.', '')
        if not any(host.endswith(d) for d in GOOD_DOMAINS):
            continue
        out.append({'title': title, 'url': href})
        if len(out) >= max_results:
            break
    return out


def infer_date(url: str, title: str) -> str | None:
    text = url + ' ' + title
    m = re.search(r'/(20\d{2})/(\d{1,2})/(\d{1,2})/', text)
    if m:
        y, mo, d = m.groups(); return f'{y}{int(mo):02d}{int(d):02d}'
    m = re.search(r'(20\d{2})[-_/](\d{1,2})[-_/](\d{1,2})', text)
    if m:
        y, mo, d = m.groups(); return f'{y}{int(mo):02d}{int(d):02d}'
    m = re.search(r'(20\d{2})', text)
    if m:
        return f'{m.group(1)}0101'
    return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--people-json', type=Path, required=True)
    ap.add_argument('--out-dir', type=Path, default=Path('datasets/discovery'))
    ap.add_argument('--max-results-per-query', type=int, default=5)
    ap.add_argument('--sleep', type=float, default=0.8)
    args = ap.parse_args()
    people = json.loads(args.people_json.read_text(encoding='utf-8'))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    summary = []
    for person in people:
        name = person['name'] if isinstance(person, dict) else str(person)
        seen, candidates = set(), []
        print('[person]', name, flush=True)
        for tmpl in QUERY_TEMPLATES:
            q = tmpl.format(name=name)
            try:
                results = ddg_search(q, args.max_results_per_query)
                print(' query', q, 'results', len(results), flush=True)
            except Exception as exc:
                print(' query_error', q, type(exc).__name__, exc, flush=True)
                results = []
            for r in results:
                url = r['url'].split('#')[0]
                if url in seen:
                    continue
                seen.add(url)
                date = infer_date(url, r['title'])
                candidates.append({
                    'date': date or '20000101',
                    'title': r['title'][:180] or f'{name} transcript',
                    'url': url,
                    'type': 'pdf' if url.lower().split('?')[0].endswith('.pdf') else 'html',
                    'target': name,
                    'discovered_date_missing': date is None,
                })
            time.sleep(args.sleep)
        out = args.out_dir / f'{slugify(name)}_candidates.json'
        out.write_text(json.dumps(candidates, ensure_ascii=False, indent=2), encoding='utf-8')
        summary.append({'name': name, 'slug': slugify(name), 'candidates': len(candidates), 'output': str(out)})
        print(' candidates', len(candidates), out, flush=True)
    summary_path = args.out_dir / 'discovery_summary.json'
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    print('[done]', summary_path, flush=True)

if __name__ == '__main__':
    main()
