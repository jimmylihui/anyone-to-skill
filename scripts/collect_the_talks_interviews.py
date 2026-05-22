#!/usr/bin/env python3
"""Collect The Talks interview pages as per-person transcript datasets."""
from __future__ import annotations

import argparse
import json
import re
import time
from collections import OrderedDict
from datetime import datetime
from pathlib import Path

import requests
from bs4 import BeautifulSoup

CATEGORY_PAGES = {
    "Film & Television": [
        "https://the-talks.com/interviews/film/",
        "https://the-talks.com/interviews/all/actor/",
        "https://the-talks.com/interviews/film/film-director/",
        "https://the-talks.com/interviews/film/hollywood-icons/",
        "https://the-talks.com/interviews/film/screenwriter/",
    ],
    "Music": [
        "https://the-talks.com/interviews/music/",
        "https://the-talks.com/interviews/music/singer/",
        "https://the-talks.com/interviews/music/songwriter/",
        "https://the-talks.com/interviews/music/musician/",
        "https://the-talks.com/interviews/music/music-producer/",
        "https://the-talks.com/interviews/music/guitarist/",
    ],
    "Sports": [
        "https://the-talks.com/interviews/sports/",
    ],
    "Business & Technology": [
        "https://the-talks.com/interviews/business/",
    ],
    "Arts & Culture": [
        "https://the-talks.com/interviews/art/",
        "https://the-talks.com/interviews/architecture/",
        "https://the-talks.com/interviews/food/",
        "https://the-talks.com/interviews/literature/",
        "https://the-talks.com/interviews/fashion/",
        "https://the-talks.com/interviews/dance/",
        "https://the-talks.com/interviews/art/artist/",
        "https://the-talks.com/interviews/literature/writer/",
        "https://the-talks.com/interviews/fashion/fashion-designer/",
        "https://the-talks.com/interviews/dance/dancer/",
    ],
    "Media & Internet": [
        "https://the-talks.com/interviews/all/photographer/",
        "https://the-talks.com/interviews/all/journalist/",
    ],
}

SKIP_NAMES = {
    "The National", "Massive Attack", "Daft Punk", "Black Eyed Peas", "Kings Of Leon",
}
SESSION = requests.Session()
SESSION.headers.update({"User-Agent": "Mozilla/5.0 (compatible; InterviewDatasetBuilder/1.0)"})


def norm_ws(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


def safe_name(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", text)[:90].strip("_")


def slugify(text: str) -> str:
    text = text.lower().replace("’", "").replace("'", "")
    text = re.sub(r"[^a-z0-9]+", "-", text).strip("-")
    return text


def fetch(url: str) -> str:
    r = SESSION.get(url, timeout=30)
    r.raise_for_status()
    return r.text


def links_from_category(url: str) -> list[dict]:
    soup = BeautifulSoup(fetch(url), "html.parser")
    out = []
    for a in soup.find_all("a", href=True):
        href = a["href"].strip()
        if "/interview/" not in href:
            continue
        title = norm_ws(a.get_text(" ", strip=True))
        if " read interview" in title.lower():
            title = re.sub(r"\s*read interview\s*$", "", title, flags=re.I)
        name = title.split(":")[0].strip()
        name = re.sub(r"\s+", " ", name)
        if not name or len(name.split()) > 5 or len(name) > 60:
            continue
        if name in SKIP_NAMES:
            continue
        if not href.startswith("http"):
            href = "https://the-talks.com" + href
        out.append({"name": name, "url": href.rstrip("/") + "/", "listing_title": title})
    return out


def parse_interview(url: str) -> dict:
    html = fetch(url)
    soup = BeautifulSoup(html, "html.parser")
    date = ""
    for script in soup.find_all("script", type="application/ld+json"):
        try:
            data = json.loads(script.string or "{}")
        except Exception:
            continue
        if isinstance(data, dict):
            dp = data.get("datePublished") or data.get("dateModified")
            if dp:
                date = re.sub(r"\D", "", str(dp))[:8]
                break
    if not date:
        m = re.search(r"\b(20\d{2}|19\d{2})-\d{2}-\d{2}\b", html)
        if m:
            date = re.sub(r"\D", "", m.group(0))[:8]
    title = norm_ws((soup.find("title").get_text(" ", strip=True) if soup.find("title") else "The Talks Interview"))
    for tag in soup(["script", "style", "nav", "footer", "header", "aside", "form"]):
        tag.decompose()
    lines = [norm_ws(x) for x in soup.get_text("\n", strip=True).split("\n")]
    lines = [x for x in lines if x]
    # Trim repetitive site chrome before the short profile/interview body.
    if "Short Profile" in lines:
        start = max(0, lines.index("Short Profile") - 1)
        lines = lines[start:]
    text = "\n".join(lines)
    return {"title": title, "date": date or "19000101", "text": text}


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + ("\n" if rows else ""), encoding="utf-8")


def collect_one(item: dict, category: str, out_root: Path, min_chars: int) -> tuple[bool, str]:
    name, url = item["name"], item["url"]
    slug = slugify(name) + "-thetalks"
    base = out_root / slug
    raw = base / "raw_sources"
    raw.mkdir(parents=True, exist_ok=True)
    parsed = parse_interview(url)
    text = parsed["text"]
    if len(text) < min_chars:
        return False, f"too short {len(text)} {name}"
    txt = raw / f"01_{parsed['date']}_{safe_name(name)}_The_Talks.txt"
    txt.write_text(text, encoding="utf-8")
    rec = {
        "date": parsed["date"],
        "title": parsed["title"],
        "url": url,
        "type": "html",
        "source_type": "the_talks_interview",
        "person_category": category,
        "target": name,
        "text_file": str(txt),
        "transcript_chars": len(text),
    }
    write_jsonl(base / "all_sources.jsonl", [rec])
    write_jsonl(base / "train.jsonl", [rec])
    write_jsonl(base / "test.jsonl", [])
    (base / "train_corpus.txt").write_text(f"# {parsed['title']}\nDate: {parsed['date']}\nURL: {url}\n\n{text}\n", encoding="utf-8")
    (base / "test_corpus.txt").write_text("", encoding="utf-8")
    (base / "errors.json").write_text("[]\n", encoding="utf-8")
    meta = {
        "target": name,
        "slug": slug,
        "created_at": datetime.now().isoformat(),
        "unit": "web_transcript_document",
        "source_count": 1,
        "train_count": 1,
        "test_count": 0,
        "train_chars": len(text),
        "test_chars": 0,
        "person_category": category,
        "split_policy": "Single transcript; train only until more temporal sources are collected",
    }
    (base / "metadata.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    (base / "README.md").write_text(f"# {name} The Talks dataset\n\nCategory: {category}\nSources: 1\nTrain: 1\nTest: 0\n", encoding="utf-8")
    return True, slug


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-root", default="datasets")
    ap.add_argument("--max-per-category", type=int, default=60)
    ap.add_argument("--sleep", type=float, default=0.25)
    ap.add_argument("--min-chars", type=int, default=1800)
    args = ap.parse_args()
    out_root = Path(args.out_root)
    sources_dir = out_root / "sources"
    sources_dir.mkdir(parents=True, exist_ok=True)
    summary = {}
    for category, pages in CATEGORY_PAGES.items():
        seen = OrderedDict()
        for page in pages:
            try:
                for item in links_from_category(page):
                    seen.setdefault(item["url"], item)
            except Exception as exc:
                print("[category-error]", category, page, repr(exc), flush=True)
        items = list(seen.values())[: args.max_per_category]
        ok, errors = [], []
        for idx, item in enumerate(items, 1):
            print(f"[{category}] {idx}/{len(items)} {item['name']}", flush=True)
            try:
                success, msg = collect_one(item, category, out_root, args.min_chars)
                (ok if success else errors).append(msg)
            except Exception as exc:
                errors.append(f"{item['name']}: {repr(exc)}")
                print(" error", errors[-1], flush=True)
            time.sleep(args.sleep)
        manifest = [{**item, "person_category": category, "source_type": "the_talks_interview"} for item in items]
        (sources_dir / f"the-talks-{slugify(category)}.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        summary[category] = {"candidates": len(items), "collected": len(ok), "errors": errors[:20]}
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
