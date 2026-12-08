# Nepal News Search
### Which search method finds the most relevant Nepali news: keyword, semantic or hybrid?

A complete search system built over the latest 2,000 OnlineKhabar English articles. It implements four retrieval methods (TF-IDF, BM25, semantic embeddings, hybrid BM25 + embeddings), evaluates them with Precision@5 on 10 test queries, and serves them through a Streamlit interface.

---

## 1. Project structure

```
nepal_news_search/
├── collect.py          # Step 1  – download articles from the WP-JSON API
├── search_engine.py    # Steps 2-4 – cleaning, indexing, retrieval, ranking, snippets
├── evaluate.py         # Step 5  – judging, Precision@5, CSV export, category breakdown
├── app.py              # Step 6  – Streamlit interface
├── requirements.txt
├── data/               # articles_raw.jsonl, embeddings.npy (generated)
└── eval/               # labels.json, results.csv (generated)
```

## 2. Quick start

```bash
python -m venv venv && source venv/bin/activate      # Windows: venv\Scripts\activate
pip install -r requirements.txt
python collect.py                  # ~1 min, creates data/articles_raw.jsonl
python search_engine.py "floods"   # builds the index, prints top 5 per method
python evaluate.py                 # interactive judging + Precision@5 table
streamlit run app.py               # opens http://localhost:8501
```
First run downloads the embedding model (~90 MB) and encodes 2,000 articles (about 1–3 minutes on CPU). Embeddings are cached in `data/embeddings.npy`, so later runs start instantly. If you re-download articles, delete that file.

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

### Step 1 – Data collection (`collect.py`)
- Endpoint: `https://english.onlinekhabar.com/wp-json/wp/v2/posts?per_page=100&page=N&_fields=id,date,link,title,content`
- `_fields` limits the response to the five fields we need, which keeps downloads small.
- Pages 1–20 × 100 posts = 2,000 articles, newest first.
- Robustness: 3 retries per page with a pause, a 1-second delay between pages (polite scraping), de-duplication by `id`, UTF-8 JSON Lines output (one article per line, easy to stream and inspect).
- Note: new articles are published continuously, so page boundaries can shift between requests; de-duplication handles overlaps, so you may end up with slightly fewer than 2,000.

### Step 2 – Text preparation (`search_engine.py`)
The assignment hints that different methods want different preparation, so we keep two views of each article:

| View | Used by | Processing |
|---|---|---|
| Sparse tokens | TF-IDF, BM25 | HTML stripped → entities unescaped (`&amp;` → `&`) → lowercased → regex tokenisation `[a-z0-9]+` → English stop words removed |
| Natural text | Embeddings, snippets | HTML stripped and whitespace collapsed only; casing, punctuation and sentence structure preserved |

Why: sparse methods match exact tokens, so normalising (case, stop words) removes noise and shrinks the vocabulary. Transformer embedding models were trained on natural text and use word order and context, so stop words ("not", "in") carry meaning and should stay.

Embedding input = title + first 200 words of the article. MiniLM truncates at roughly 256 tokens, and the headline plus lead paragraph usually captures what a news article is about.

### Step 3 – Indexing

**TF-IDF.** Each article becomes a vector where each term is weighted by `tf × idf`: frequent in this article but rare across the corpus means informative. Query and documents are compared with cosine similarity.

**BM25 (Okapi).** A probabilistic refinement of TF-IDF:

```
score(q, d) = Σ_t  IDF(t) · f(t,d)·(k1+1) / ( f(t,d) + k1·(1 − b + b·|d|/avgdl) )
```
- `k1` (≈1.5) makes term frequency saturate: the 10th mention of a word adds far less than the 2nd.
- `b` (≈0.75) normalises for document length so long articles don't win just by being long.

**Dense embeddings.** `all-MiniLM-L6-v2` (384 dimensions, free, CPU-friendly) maps text to vectors so that similar *meanings* are close, even without shared words ("poll" ≈ "election"). Vectors are L2-normalised, so cosine similarity equals a dot product. With 2,000 documents, an exact NumPy matrix–vector product takes under a millisecond, so a vector database (FAISS, Chroma, Qdrant) would add complexity without benefit. It would become worthwhile beyond roughly 100k documents.

**Hybrid.** Combines BM25 (exact words, names, numbers) and embeddings (meaning). See Step 4.

**Choice summary.** We deliberately index all four so the report can answer the research question empirically rather than by assumption.

### Step 4 – Retrieval & ranking
Every method returns the top 10 articles with: title, link, date, score and a snippet.

**Snippet generation:** split the article into sentences, pick the sentence sharing the most query terms (after tokenisation) and append the next sentence if there is room, truncated to about 260 characters.

**Reciprocal Rank Fusion (RRF):**
```
RRF(d) = Σ over rankers r  of  1 / (k + rank_r(d)),     k = 60
```
We take the top 100 from BM25 and the top 100 from the semantic ranker and sum the reciprocal ranks.

*Worked example* (k = 60):

| Article | BM25 rank | Semantic rank | RRF score |
|---|---|---|---|
| A | 1 | 5 | 1/61 + 1/65 = 0.01639 + 0.01538 = **0.03177** |
| B | 3 | 2 | 1/63 + 1/62 = 0.01587 + 0.01613 = **0.03200** |
| C | 2 | not in top 100 | 1/62 = **0.01613** |

B wins: it ranks well in both lists. C ranks #2 in BM25 but is invisible to semantic search, so it is demoted. RRF rewards agreement.

*Why RRF and not a weighted score sum?* BM25 scores (unbounded, e.g. 12.7) and cosine similarities (0–1) are on incompatible scales; combining them needs normalisation that is sensitive to outliers. RRF uses only ranks, has one robust parameter, and needs no tuning. (Extension idea: compare with min-max-normalised weighted fusion.)

### Step 5 – Evaluation (`evaluate.py`)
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

### Step 6 – Interface (`app.py`)
- Search box with example-query buttons
- Method selector (TF-IDF / BM25 / Semantic / Hybrid)
- "Compare all methods" mode showing four columns side by side
- Adjustable result count, and an optional date-range filter
- Each result: clickable title, date, score, snippet

## 5. Results template (fill in after running `evaluate.py`)

| Method | Mean P@5 | Named entity | Topical | Paraphrase | Event |
|---|---|---|---|---|---|
| TF-IDF | | | | | |
| BM25 | | | | | |
| Semantic | | | | | |
| Hybrid (RRF) | | | | | |

**Expected pattern (verify, don't assume):** BM25 ≥ TF-IDF; semantic wins on paraphrased queries and loses on rare names; hybrid is most consistent. If your results differ, that is an interesting finding, so explain it.

## 6. Suggested report outline
1. Introduction and research question
2. Data (source, size, date range, example article, cleaning issues found)
3. Methods (sections 3–4 above, in your own words)
4. Experimental setup (queries, relevance guideline, pooling)
5. Results (table + 2–3 case studies where methods disagreed, with screenshots from the app's comparison mode)
6. Discussion (why each method succeeded or failed, trade-offs in speed and complexity)
7. Limitations and future work

## 7. Limitations
- Only 10 queries and one judge: results are indicative, not statistically significant (report this honestly).
- Precision@5 ignores recall and ranking order inside the top 5 (consider adding MRR or nDCG).
- Only the latest 2,000 articles: some topics have few or no relevant documents.
- English-only; Nepali queries or transliterated names ("Oli", "Olee") won't match well.
- Embedding model is general-purpose, not tuned for news.
- Judging from snippets may miss nuance.

## 8. Extensions
- Multilingual model (`paraphrase-multilingual-MiniLM-L12-v2`) for Nepali
- Cross-encoder re-ranking (`cross-encoder/ms-marco-MiniLM-L-6-v2`) of the top 20
- Compare RRF `k` values (10, 60, 100) and weighted fusion
- Add recall via a few queries with known relevant article sets, and nDCG
- Chunk long articles into paragraphs and embed each
- Highlight query terms in snippets

## 9. Troubleshooting
| Problem | Fix |
|---|---|
| `collect.py` gets 403/blocked | Check you're online; try again later; keep the User-Agent header |
| Fewer than 2,000 articles | Expected: duplicates are removed; rerun later or raise the page limit |
| Model download slow | One-time; set `HF_HOME` to a folder with space |
| Stale results after re-download | Delete `data/embeddings.npy` |
| `streamlit` can't find modules | Run it from the project folder |
# OnlineNewsSearch
# OnlineNewsSearch
