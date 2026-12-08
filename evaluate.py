"""Step 5: Evaluation. For 10 queries, judge the top 5 results of each method and report Precision@5.
Judgments are pooled: each (query, article) pair is asked only once and saved to eval/labels.json,
so you can stop and resume any time."""
import csv, json
from collections import defaultdict
from pathlib import Path
from search_engine import SearchEngine, METHODS

# (query, category). Edit these to suit the news you downloaded.
# Categories: entity = exact names/terms, topical = general topic,
#             paraphrase = vague wording with few shared words, event = news events
QUERY_SET = [
    ("Nepal India border dispute Lipulekh", "entity"),
    ("Nepal cricket team match", "entity"),
    ("Kathmandu air pollution", "topical"),
    ("hydropower electricity export", "topical"),
    ("Nepal budget and economy", "topical"),
    ("natural disasters killing people", "paraphrase"),
    ("trouble for foreign trekkers in the mountains", "paraphrase"),
    ("monsoon floods and landslides", "event"),
    ("government formation political parties", "event"),
    ("students exam results", "event"),
]
QUERIES = [q for q, _ in QUERY_SET]
CATEGORY = dict(QUERY_SET)
LABELS = Path("eval/labels.json")

def main():
    Path("eval").mkdir(exist_ok=True)
    eng = SearchEngine()
    labels = json.loads(LABELS.read_text()) if LABELS.exists() else {}
    results = {q: {m: eng.search(q, m, 5) for m in METHODS} for q in QUERIES}

    for q in QUERIES:
        pool = {r["id"]: r for m in METHODS for r in results[q][m]}
        for aid, r in pool.items():
            key = f"{q}|{aid}"
            if key in labels:
                continue
            print(f"\nQUERY: {q}\nTITLE: {r['title']}\nSNIPPET: {r['snippet']}")
            ans = input("Relevant? [y/n]: ").strip().lower()
            labels[key] = 1 if ans.startswith("y") else 0
            LABELS.write_text(json.dumps(labels, indent=1))

    # Precision@5 table + CSV
    prec = {}  # (query, method) -> P@5
    for q in QUERIES:
        for m in METHODS:
            prec[(q, m)] = sum(labels[f"{q}|{r['id']}"] for r in results[q][m]) / 5

    print("\nPrecision@5 per query")
    print(f"{'query':45s}{'category':12s}" + "".join(f"{m:>10s}" for m in METHODS))
    for q in QUERIES:
        print(f"{q[:44]:45s}{CATEGORY[q]:12s}" + "".join(f"{prec[(q, m)]:10.2f}" for m in METHODS))
    print(f"{'MEAN (all queries)':57s}" + "".join(
        f"{sum(prec[(q, m)] for q in QUERIES)/len(QUERIES):10.2f}" for m in METHODS))

    print("\nMean Precision@5 by query category")
    for cat in sorted(set(CATEGORY.values())):
        qs = [q for q in QUERIES if CATEGORY[q] == cat]
        print(f"{cat:57s}" + "".join(
            f"{sum(prec[(q, m)] for q in qs)/len(qs):10.2f}" for m in METHODS))

    Path("eval").mkdir(exist_ok=True)
    with open("eval/results.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["query", "category", "method", "rank", "article_id", "title", "relevant", "precision_at_5"])
        for q in QUERIES:
            for m in METHODS:
                for rank, r in enumerate(results[q][m], 1):
                    w.writerow([q, CATEGORY[q], m, rank, r["id"], r["title"],
                                labels[f"{q}|{r['id']}"], prec[(q, m)]])
    print("\nSaved eval/results.csv")

if __name__ == "__main__":
    main()
