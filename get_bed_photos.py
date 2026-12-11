"""python get_bed_photos.py: openly licensed hospital bed photos from Wikimedia Commons, with credits.

Saves data/beds/photos/*.jpg and data/beds/credits.csv (author and licence of each photo).
"""
import csv
import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request

from paths import DATA

CATEGORIES = ["Hospital beds", "Hospital wards", "Hospital rooms"]
OUT = DATA / "beds" / "photos"


def fetch(url):
    for wait in (5, 20, 60, 120):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "ward-demo/0.1 (hackathon research script)"})
            return urllib.request.urlopen(req, timeout=60).read()
        except urllib.error.HTTPError as e:
            if e.code != 429:
                raise
            time.sleep(int(e.headers.get("Retry-After") or wait))
    raise SystemExit("Wikimedia is still rate limiting; try again later")


def plain(html):
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", "", html)).strip()


OUT.mkdir(parents=True, exist_ok=True)
rows = {}
for category in CATEGORIES:
    query = {"action": "query", "format": "json", "generator": "categorymembers", "gcmtitle": "Category:" + category,
             "gcmtype": "file", "gcmlimit": 200, "prop": "imageinfo", "iiprop": "url|mime|extmetadata", "iiurlwidth": 960,
             "iiextmetadatafilter": "LicenseShortName|Artist"}
    pages = json.loads(fetch("https://commons.wikimedia.org/w/api.php?" + urllib.parse.urlencode(query)))
    for pid, page in pages["query"]["pages"].items():
        info = page.get("imageinfo", [{}])[0]
        if info.get("mime") in ("image/jpeg", "image/png") and info.get("thumburl"):
            meta = info["extmetadata"]
            rows[pid] = [pid, page["title"], plain(meta.get("Artist", {}).get("value", "")),
                         meta.get("LicenseShortName", {}).get("value", ""), info["descriptionurl"], info["thumburl"]]
    time.sleep(2)

with open(OUT.parent / "credits.csv", "w", newline="", encoding="utf-8") as f:
    csv.writer(f).writerows([["id", "title", "author", "licence", "page"], *[r[:5] for r in rows.values()]])
for pid, *_, url in rows.values():
    path = OUT / f"{pid}.jpg"
    if not path.exists():
        path.write_bytes(fetch(url))
        time.sleep(1)
print(len(rows), "photos")
