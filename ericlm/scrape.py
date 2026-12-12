"""Scrape a training corpus from the public web.

Two sources, both openly licensed (CC BY-SA) and served through official APIs:

* Simple English Wikipedia - article introductions, from the official database dump
* Stack Exchange           - top-voted questions and their accepted answers (gives Q&A shape)

Output: data/raw/wiki.jsonl and data/raw/stackexchange.jsonl
"""
from __future__ import annotations

import argparse
import html
import json
import re
import time
from html.parser import HTMLParser
from pathlib import Path

import requests

UA = {"User-Agent": "lm-corpus-scraper/0.1 (educational project; python-requests)"}
RAW = Path("data/raw")

# ----------------------------------------------------------------------------- Wikipedia
# Wikimedia rate-limits API crawlers and asks bulk users to take the database dump instead,
# so that is what we do: one download, then parse locally.

WIKI_DUMP = "https://dumps.wikimedia.org/simplewiki/latest/simplewiki-latest-pages-articles.xml.bz2"
_SKIP = re.compile(r"^\s*(\[\[(File|Image|Category):|\{\||\||!|__|(\d+px|thumb|right|left|center|upright)[^ ]*\|)", re.I)


def _download(url: str, dest: Path):
    if dest.exists():
        print(f"[wiki] using existing {dest}")
        return
    tmp = dest.with_suffix(".part")
    with requests.get(url, headers=UA, stream=True, timeout=60) as r:
        r.raise_for_status()
        total, done, t0 = int(r.headers.get("content-length", 0)), 0, time.time()
        with tmp.open("wb") as f:
            for chunk in r.iter_content(1 << 20):
                f.write(chunk)
                done += len(chunk)
                if time.time() - t0 > 10:
                    t0 = time.time()
                    print(f"[wiki] downloading dump {done / 1e6:5.0f} / {total / 1e6:.0f} MB", flush=True)
    tmp.rename(dest)


def _intro(args: tuple[str, str]) -> str | None:
    """Plain-text introduction (everything before the first heading) of one article."""
    import mwparserfromhell

    title, wikitext = args
    lead = re.split(r"^==", wikitext, maxsplit=1, flags=re.M)[0][:6000]
    lead = re.sub(r"<ref[^>]*?/>|<ref.*?</ref>|<!--.*?-->", "", lead, flags=re.S)
    try:
        text = mwparserfromhell.parse(lead).strip_code()
    except Exception:
        return None
    lines = [ln.strip() for ln in text.split("\n")]
    lines = [ln for ln in lines if ln and not _SKIP.match(ln)]
    text = re.sub(r"\(\s*[,;]?\s*\)", "", "\n".join(lines))
    text = re.sub(r"[ \t]+", " ", text).strip()
    return json.dumps({"title": title, "text": text}, ensure_ascii=False) if len(text) >= 200 else None


def _pages(dump: Path):
    import bz2
    import xml.etree.ElementTree as ET

    with bz2.open(dump, "rb") as f:
        for _, el in ET.iterparse(f):
            if not el.tag.endswith("}page"):
                continue
            ns = el.tag[: -len("page")]
            if el.findtext(f"{ns}ns") == "0" and el.find(f"{ns}redirect") is None:
                text = el.findtext(f"{ns}revision/{ns}text") or ""
                if "isambiguation" not in text[-600:]:
                    yield el.findtext(f"{ns}title"), text
            el.clear()


def scrape_wikipedia(max_articles: int):
    from multiprocessing import Pool

    RAW.mkdir(parents=True, exist_ok=True)
    dump, path = RAW / "simplewiki.xml.bz2", RAW / "wiki.jsonl"
    _download(WIKI_DUMP, dump)
    n, t0 = 0, time.time()
    with path.open("w") as out, Pool() as pool:
        for row in pool.imap(_intro, _pages(dump), chunksize=200):
            if row:
                out.write(row + "\n")
                n += 1
                if n % 20000 == 0:
                    print(f"[wiki] {n:>7,} articles  {time.time() - t0:4.0f}s", flush=True)
                if n >= max_articles:
                    break
    print(f"[wiki] done: {n:,} articles -> {path}")


# ----------------------------------------------------------------------------- Stack Exchange

SE_API = "https://api.stackexchange.com/2.3"
SE_SITES = [
    "cooking", "travel", "english", "history", "movies", "scifi", "worldbuilding",
    "philosophy", "biology", "physics", "outdoors", "gardening", "pets",
]


class _Text(HTMLParser):
    """Minimal HTML -> text: keeps paragraphs, drops code blocks and images."""

    def __init__(self):
        super().__init__()
        self.parts: list[str] = []
        self.skip = 0

    def handle_starttag(self, tag, attrs):
        if tag == "pre":
            self.skip += 1
        elif tag in ("p", "br", "li", "blockquote", "h1", "h2", "h3"):
            self.parts.append("\n")
        if tag == "li":
            self.parts.append("- ")

    def handle_endtag(self, tag):
        if tag == "pre":
            self.skip = max(0, self.skip - 1)
        elif tag == "p":
            self.parts.append("\n")

    def handle_data(self, data):
        if not self.skip:
            self.parts.append(data)


def html_to_text(s: str) -> str:
    p = _Text()
    p.feed(s)
    text = "".join(p.parts)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r" ?\n ?", "\n", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def _se_get(session, url, params):
    for _ in range(5):
        r = session.get(url, params=params, timeout=30)
        data = r.json()
        if "error_id" in data:
            if data.get("error_name") == "throttle_violation":
                print(f"[stackexchange] throttled: {data.get('error_message')}")
                return None
            time.sleep(5)
            continue
        if data.get("backoff"):
            time.sleep(data["backoff"] + 1)
        return data
    return None


def scrape_stackexchange(pages_per_site: int):
    RAW.mkdir(parents=True, exist_ok=True)
    path = RAW / "stackexchange.jsonl"
    session = requests.Session()
    session.headers.update(UA)
    n = 0
    with path.open("w") as out:
        for site in SE_SITES:
            for page in range(1, pages_per_site + 1):
                qs = _se_get(session, f"{SE_API}/questions", {
                    "site": site, "order": "desc", "sort": "votes",
                    "pagesize": 100, "page": page,
                })
                if qs is None:
                    print(f"[stackexchange] stopping early with {n:,} pairs -> {path}")
                    return
                by_answer = {q["accepted_answer_id"]: q for q in qs["items"] if q.get("accepted_answer_id")}
                if by_answer:
                    ans = _se_get(session, f"{SE_API}/answers/{';'.join(map(str, by_answer))}", {
                        "site": site, "pagesize": 100, "filter": "withbody",
                    })
                    if ans is None:
                        print(f"[stackexchange] stopping early with {n:,} pairs -> {path}")
                        return
                    for a in ans["items"]:
                        q = by_answer.get(a["answer_id"])
                        text = html_to_text(a.get("body", ""))
                        if q and len(text) >= 80:
                            out.write(json.dumps({
                                "site": site, "q": html.unescape(q["title"]), "a": text,
                            }, ensure_ascii=False) + "\n")
                            n += 1
                print(f"[stackexchange] {site:<14} page {page:>2}  total {n:>6,}  "
                      f"quota left {qs.get('quota_remaining')}", flush=True)
                if not qs.get("has_more"):
                    break
                time.sleep(0.3)
    print(f"[stackexchange] done: {n:,} Q&A pairs -> {path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", choices=["all", "wiki", "stackexchange"], default="all")
    ap.add_argument("--max-articles", type=int, default=300_000, help="Wikipedia article cap")
    ap.add_argument("--se-pages", type=int, default=10, help="pages (x100 questions) per Stack Exchange site")
    args = ap.parse_args()
    if args.source in ("all", "stackexchange"):
        scrape_stackexchange(args.se_pages)
    if args.source in ("all", "wiki"):
        scrape_wikipedia(args.max_articles)


if __name__ == "__main__":
    main()
