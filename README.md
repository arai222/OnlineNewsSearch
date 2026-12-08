# Nepal News Search
### Which search method finds the most relevant Nepali news: keyword, semantic or hybrid?

A complete search system built over the latest 2,000 OnlineKhabar English articles. It implements four retrieval methods (TF-IDF, BM25, semantic embeddings, hybrid BM25 + embeddings), evaluates them with Precision on 10 test queries, and serves them through a Streamlit interface. 

## The Four Retrieval Methods
1. TF-IDF: Scores words by how often they appear in a document compared to how rare they are across all documents. Good for exact keyword matching, though it misses synonyms and phrasing variations.

2. BM25: An upgraded, smarter version of keyword matching (often used in classic search engines). It rewards matching keywords while preventing a very long document or a repeated word from unfairly dominating the score.

3. Semantic Embeddings: It converts text into numerical vectors that capture meaning, not just exact words. This helps find relevant items even when the wording is different.

4. Hybrid (BM25 + Embeddings): Combines keyword matching (BM25) with meaning-based search (embeddings), balancing exact term precision with broader semantic understanding.


## 1. Project structure

```
nepal_news_search/
├── collect.py          # Step 1  – downloaded all the articles from the WP-JSON API
├── search_engine.py    # Steps 2-4 – cleaning, indexing, retrieval, ranking, snippets
├── evaluate.py         # Step 5  – judging, Precision@5, CSV export, category breakdown
├── app.py              # Step 6  – Streamlit interface
├── requirements.txt    # txt file containing all the dependencies we will be needing in this project
├── data/               # articles_raw.jsonl, embeddings.npy (generated)
└── eval/               # labels.json, results.csv (generated)
```

## 2. How to start?

```bash
python -m venv venv && source venv/bin/activate      # Windows: venv\Scripts\activate
pip install -r requirements.txt
python collect.py                  # ~1 min, creates data/articles_raw.jsonl
python search_engine.py "floods"   # builds the index, prints top 5 per method
python evaluate.py                 # interactive judging + Precision@5 table
streamlit run app.py               # opens http://localhost:8501
```
Run the above steps in the terminal of your IDE after opening a folder containing all the files. 

## 3. System architecture

```
 OnlineKhabar API ──► collect.py ──► articles_raw.jsonl
                                          │
                                          ▼
                              strip HTML (BeautifulSoup)
                          ┌───────────────┴────────────────┐
                          ▼                                ▼
          lowercase + stop-word removal          keep original sentences
                          │                                │
              ┌───────────┴──────────┐                     ▼
              ▼                      ▼            MiniLM sentence embeddings
           TF-IDF                  BM25                    (dense)
              │                      │                     │
              │                      └──────┬──────────────┘
              │                             ▼
              │                  Reciprocal Rank Fusion  (hybrid)
              ▼                             ▼
          top-10 results with snippets ◄────┘
                          │
                          ▼
              Streamlit UI  /  evaluate.py
```

## 4. Step-by-step details

1. Collecting the articles: A script *collect.py* pulls news stories from OnlineKhabar and saves them into a file *articles_raw.jsonl*.
2. Removing messy web code: Raw articles often come wrapped in hidden webpage formatting (HTML). *BeautifulSoup* strips that code away so only the actual article text remains.
3. Because searching by exact words and searching by meaning need slightly different preparation, the text splits into two paths:
   1. Left path (for keyword matching): Converting letters to lowercase and removing common filler words (like "the", "is", or "and") so searches will focus on meaningful words.
   2. Right path (for meaning matching): Keeping the original sentences intact so a language model (MiniLM) can turn each sentence into a list of numbers representing its meaning.
  
4. Finding the Best Matches
   1. TF-IDF & BM25 (Keyword searchers): Looks for the exact word matches and reward words that are important or unusual rather than overly common.
   2. MiniLM embeddings (Meaning searcher): Finds articles that talk about the same idea even if they use different words.
   3. Reciprocal Rank Fusion (Team-up / Hybrid): Blends the rankings from BM25 and the meaning search so you get the strengths of both exact word matches and overall meaning.
- Pages 1–20 × 100 posts = 2,000 articles, newest first.
- Robustness: 3 retries per page with a pause, a 1-second delay between pages (polite scraping), de-duplication by `id`, UTF-8 JSON Lines output (one article per line, easy to stream and inspect).
- Note: new articles are published continuously, so page boundaries can shift between requests; de-duplication handles overlaps, so you may end up with slightly fewer than 2,000.

5. Showing Results and Checking Accuracy
   1. Top-10 results with snippets: Picks the 10 best-matching articles and shows short preview excerpts for a quick scan of what each story is about.
   2. Streamlit UI / evaluate.py: Lets real users search through a simple webpage (Streamlit UI) while evaluate.py grades how well the system is performing behind the scenes.



## 5. Evaluation (`evaluate.py`)
**Metric: Precision@5** = (relevant results in the top 5) / 5, averaged over the 10 queries.

**Query design** (edit `QUERIES` in `evaluate.py`; each has a category so you can analyse where methods differ):

| Category | Purpose | Example |
|---|---|---|
| Named entity / exact | favours keyword | "Balen Shah Kathmandu mayor" |
| Topical | general | "Kathmandu air pollution" |
| Paraphrase / vague | favours semantic | "natural disasters killing people" |
| Event | mixed | "monsoon floods and landslides" |

**Pooled judging:** the top-5 lists of all four methods are merged per query and each unique article is judged once, so a given article is never judged "relevant" for one method and "not relevant" for another. Judgments are saved to `eval/labels.json`, so you can resume.

**Relevance guideline** (write this in your report and apply consistently): *relevant* = the article is mainly about what the query asks, judged from the title and snippet (open the link if unsure); *not relevant* = merely mentions a query word in passing.

**Outputs:** a printed table, `eval/results.csv` (per query and method), and a mean Precision@5 per category and method.

## 6. Interface (`app.py`)
- Search box with example-query buttons
- Method selector (TF-IDF / BM25 / Semantic / Hybrid)
- "Compare all methods" mode showing four columns side by side
- Adjustable result count, and an optional date-range filter
- Each result: clickable title, date, score, snippet


# 7. Troubleshooting
| Problem | Fix |
|---|---|
| `collect.py` gets 403/blocked | Check you're online; try again later; keep the User-Agent header |
| Fewer than 2,000 articles | Expected: duplicates are removed; rerun later or raise the page limit |
| Model download slow | One-time; set `HF_HOME` to a folder with space |
| Stale results after re-download | Delete `data/embeddings.npy` |
| `streamlit` can't find modules | Run it from the project folder |


# 8. Reference

- [DeepLearning.AI, Large Language Models with Semantic Search](https://www.deeplearning.ai/short-courses/large-language-models-semantic-search/)
- [Abhishek Thakur, BM25, hybrid search and rank fusion](https://github.com/abhishekkrthakur/search)
- [Sentence Transformers, semantic search with embeddings](https://sbert.net/examples/sentence_transformer/applications/semantic-search/README.html)


