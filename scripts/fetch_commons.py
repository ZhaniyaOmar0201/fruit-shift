"""Download natural fruit photos from Wikimedia Commons, with licence and author for each file.

Why Commons: every file has a known free licence and author, and the MediaWiki API is
the official way to get them (no HTML scraping, robots.txt does not apply to api.php use
as documented by Wikimedia). We send a descriptive User-Agent and pause between requests,
as the Wikimedia API etiquette asks.

For each class we read the files of a few categories and of their direct sub-categories
(skipping sub-categories about videos, drawings, trees, diseases ...), remove duplicates,
shuffle with a fixed seed and keep at most --per-class files. Images are 500 px thumbnails.

Output:
  data/web/<class>/commons/<pageid>.jpg
  data/web_sources.csv   (class, pageid, title, licence, author, file page URL)

Usage: python scripts/fetch_commons.py --per-class 250 --contact you@example.com
"""
import argparse
import csv
import os
import random
import re
import time

import requests

API = "https://commons.wikimedia.org/w/api.php"
CATEGORIES = {
    "apple": ["Apples", "Apples for sale", "Red apples", "Green apples"],
    "banana": ["Bananas", "Bananas for sale", "Banana bunches"],
    "grape": ["Grapes", "Table grapes", "Grapes for sale"],
    "mandarin": ["Mandarins", "Mandarin oranges", "Tangerines"],
    "orange": ["Oranges", "Oranges for sale", "Orange cuts"],
}
SKIP_SUBCAT = re.compile(r"video|juice|tree|flower|blossom|mold|mould|scab|disease|pest|drawing|"
                         r"painting|art\b|in art|illustration|logo|stamp|map|wine|leaf|leaves|seed|"
                         r"genome|botanical|plantation|field|vineyard|farm|museum|statue|sculpture", re.I)
SKIP_TITLE = re.compile(r"drawing|painting|illustration|logo|stamp|map|diagram|svg|engraving|"
                        r"herbarium|label|poster|wine", re.I)


def api_get(session, params):
    params = {**params, "format": "json", "formatversion": "2"}
    for attempt in range(5):
        r = session.get(API, params=params, timeout=30)
        if r.status_code == 429:
            time.sleep(5 * (attempt + 1))
            continue
        r.raise_for_status()
        return r.json()
    raise RuntimeError("API keeps returning 429")


def subcategories(session, cat):
    data = api_get(session, {"action": "query", "list": "categorymembers",
                             "cmtitle": f"Category:{cat}", "cmtype": "subcat", "cmlimit": "500"})
    names = [m["title"].split(":", 1)[1] for m in data.get("query", {}).get("categorymembers", [])]
    return [n for n in names if not SKIP_SUBCAT.search(n)]


def files_in(session, cat, limit=500):
    """Yield (pageid, title, thumb_url, licence, author, page_url) for image files of one category."""
    params = {"action": "query", "generator": "categorymembers", "gcmtitle": f"Category:{cat}",
              "gcmtype": "file", "gcmlimit": "100", "prop": "imageinfo",
              "iiprop": "url|mime|size|extmetadata", "iiurlwidth": "500"}
    n = 0
    while True:
        data = api_get(session, params)
        for p in data.get("query", {}).get("pages", []):
            info = (p.get("imageinfo") or [{}])[0]
            if info.get("mime") not in ("image/jpeg", "image/png") or SKIP_TITLE.search(p["title"]):
                continue
            if min(info.get("width", 0), info.get("height", 0)) < 300:
                continue
            meta = info.get("extmetadata", {})
            lic = meta.get("LicenseShortName", {}).get("value", "")
            author = re.sub(r"<[^>]+>", "", meta.get("Artist", {}).get("value", "")).strip()
            yield p["pageid"], p["title"], info.get("thumburl"), lic, author, info.get("descriptionurl")
            n += 1
            if n >= limit:
                return
        if "continue" not in data:
            return
        params.update(data["continue"])
        time.sleep(0.2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dst", default="data/web")
    ap.add_argument("--per-class", type=int, default=250)
    ap.add_argument("--contact", required=True, help="your e-mail, sent in the User-Agent as Wikimedia asks")
    ap.add_argument("--sources", default="data/web_sources.csv")
    a = ap.parse_args()
    rng = random.Random(0)
    s = requests.Session()
    s.headers["User-Agent"] = f"DSSC5113-student-project/1.0 ({a.contact})"

    # 1) collect candidates for every class
    cands = {}
    for label, cats in CATEGORIES.items():
        cand = {}
        for cat in cats:
            for c in [cat] + subcategories(s, cat):
                for item in files_in(s, c):
                    cand.setdefault(item[0], item + (c,))
                time.sleep(0.2)
        cands[label] = cand
        print(f"{label:9s} {len(cand)} candidates")

    # 2) a file found under two classes (e.g. both Mandarins and Oranges) is ambiguous -> drop it
    owners = {}
    for label, cand in cands.items():
        for pid in cand:
            owners.setdefault(pid, set()).add(label)
    ambiguous = {pid for pid, ls in owners.items() if len(ls) > 1}
    print(f"ambiguous files dropped: {len(ambiguous)}")

    # 3) download at most --per-class files per class, in a fixed random order
    rows = []
    for label, cand in cands.items():
        ids = sorted(pid for pid in cand if pid not in ambiguous)
        rng.shuffle(ids)
        out = os.path.join(a.dst, label, "commons")
        os.makedirs(out, exist_ok=True)
        got = 0
        for pid in ids:
            if got >= a.per_class:
                break
            _, title, url, lic, author, page, cat = cand[pid]
            path = os.path.join(out, f"{pid}.jpg")
            try:
                if not os.path.exists(path):
                    for attempt in range(4):
                        r = s.get(url, timeout=60)
                        if r.status_code == 429:
                            time.sleep(10 * (attempt + 1))
                            continue
                        r.raise_for_status()
                        with open(path, "wb") as f:
                            f.write(r.content)
                        break
                    time.sleep(0.3)
            except Exception as e:
                print(f"  skip {title}: {e}")
                continue
            if not os.path.exists(path):
                continue
            rows.append({"label": label, "pageid": pid, "title": title, "category": cat,
                         "licence": lic, "author": author, "url": page})
            got += 1
        print(f"{label:9s} downloaded {got}")

    with open(a.sources, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["label", "pageid", "title", "category", "licence", "author", "url"])
        w.writeheader()
        w.writerows(rows)
    print(f"saved {a.sources} ({len(rows)} rows)")


if __name__ == "__main__":
    main()
