# Downloading the latest 2,000 OnlineKhabar English articles (20 pages x 100)
import json
import time
import requests
from pathlib import Path

URL = ("https://english.onlinekhabar.com/wp-json/wp/v2/posts"
       "?per_page=100&page={page}&_fields=id,date,link,title,content")
OUT = Path("data/articles_raw.jsonl")


def main():
    OUT.parent.mkdir(exist_ok=True)
    seen, rows = set(), []
    for page in range(1, 21):
        for attempt in range(3):
            try:
                r = requests.get(URL.format(page=page), timeout=60,
                                 headers={"User-Agent": "Mozilla/5.0 (student project)"})
                r.raise_for_status()
                break
            except Exception as e:
                print(f"page {page} attempt {attempt+1} failed: {e}")
                time.sleep(3)
        else:
            print(f"skipping page {page}")
            continue
        for p in r.json():
            if p["id"] in seen:
                continue
            seen.add(p["id"])
            rows.append({"id": p["id"], "date": p["date"], "link": p["link"],
                         "title": p["title"]["rendered"],
                         "content": p["content"]["rendered"]})
        print(f"page {page}: total {len(rows)} articles")
        # waiting a second between requests to avoid overwhelming the server
        time.sleep(1)
    with OUT.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"Saved {len(rows)} articles to {OUT}")


if __name__ == "__main__":
    main()
