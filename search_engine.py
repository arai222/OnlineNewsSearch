# text preparation, indexing (TF-IDF, BM25, embeddings, hybrid), retrieval + snippets
import html
import json
import re
from pathlib import Path
import numpy as np
from bs4 import BeautifulSoup
from rank_bm25 import BM25Okapi
from sklearn.feature_extraction.text import TfidfVectorizer, ENGLISH_STOP_WORDS

RAW = Path("data/articles_raw.jsonl")
EMB = Path("data/embeddings.npy")
MODEL_NAME = "all-MiniLM-L6-v2"   # free, small, good for English
METHODS = ["tfidf", "bm25", "semantic", "hybrid"]

# text preparation

# uses beautiful soup to strip HTML tags and collapses extra spaces into a clean plained text


def strip_html(raw: str) -> str:
    text = BeautifulSoup(raw, "html.parser").get_text(" ")
    return re.sub(r"\s+", " ", html.unescape(text)).strip()

# tokenization and stop-word removal for TF-IDF and BM25


def tokenize(text: str):
    """Lowercase + stop-word removal. Used for TF-IDF and BM25 only."""
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in ENGLISH_STOP_WORDS]

# loading the data and cleaning them line by lune
# renaming the "content" field to "text" and returning a list of articles with cleaned text and title


def load_articles():
    arts = []
    with RAW.open(encoding="utf-8") as f:
        for line in f:
            a = json.loads(line)
            a["title"] = strip_html(a["title"])
            a["text"] = strip_html(a["content"])
            del a["content"]
            arts.append(a)
    return arts

#  Snippets

# snippet generation: find the sentence with the most query tokens, and add the next sentence if it fits within the width limit


def make_snippet(text: str, query: str, width: int = 260) -> str:
    q = set(tokenize(query))
    sents = re.split(r"(?<=[.!?])\s+", text)
    if not sents:
        return ""
    best = max(range(len(sents)),
               key=lambda i: len(q & set(tokenize(sents[i]))))
    snippet = sents[best]
    if len(snippet) < width and best + 1 < len(sents):
        snippet += " " + sents[best + 1]
    return snippet[:width].rstrip() + ("…" if len(snippet) > width else "")

# index + retrieval


class SearchEngine:
    def __init__(self, rrf_k: int = 60, pool: int = 100):
        self.articles = load_articles()
        self.rrf_k, self.pool = rrf_k, pool
        docs = [a["title"] + ". " + a["text"] for a in self.articles]
        self.tokens = [tokenize(d) for d in docs]

        # TF-IDF (cosine similarity)
        self.tfidf = TfidfVectorizer(
            analyzer=lambda x: x)  # we pass tokens directly
        self.tfidf_mat = self.tfidf.fit_transform(self.tokens)

        # BM25
        self.bm25 = BM25Okapi(self.tokens)

        # sentence embeddings (title + first ~200 words fits the model's window)
        self._model = None
        short = [a["title"] + ". " +
                 " ".join(a["text"].split()[:200]) for a in self.articles]
        if EMB.exists() and np.load(EMB).shape[0] == len(short):
            self.emb = np.load(EMB)
        else:
            self.emb = self.model.encode(short, batch_size=64, show_progress_bar=True,
                                         normalize_embeddings=True)
            np.save(EMB, self.emb)

    @property
    def model(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer
            self._model = SentenceTransformer(MODEL_NAME)
        return self._model

    # raw score vectors, one per method
    def _scores(self, query: str, method: str) -> np.ndarray:
        if method == "tfidf":
            qv = self.tfidf.transform([tokenize(query)])
            return (self.tfidf_mat @ qv.T).toarray().ravel()
        if method == "bm25":
            return np.asarray(self.bm25.get_scores(tokenize(query)))
        if method == "semantic":
            qe = self.model.encode([query], normalize_embeddings=True)[0]
            return self.emb @ qe
        raise ValueError(method)

    def search(self, query: str, method: str = "hybrid", k: int = 10):
        if method == "hybrid":
            # Reciprocal Rank Fusion of BM25 + semantic rankings:
            # score(d) = sum over rankers of 1 / (rrf_k + rank_r(d))
            fused = {}
            for m in ("bm25", "semantic"):
                s = self._scores(query, m)
                for rank, idx in enumerate(np.argsort(-s)[: self.pool], start=1):
                    fused[idx] = fused.get(idx, 0.0) + \
                        1.0 / (self.rrf_k + rank)
            top = sorted(fused.items(), key=lambda x: -x[1])[:k]
        else:
            s = self._scores(query, method)
            top = [(i, float(s[i])) for i in np.argsort(-s)[:k] if s[i] > 0]
        out = []
        for idx, score in top:
            a = self.articles[idx]
            out.append({"id": a["id"], "title": a["title"], "link": a["link"],
                        "date": a["date"][:10], "score": round(float(score), 4),
                        "snippet": make_snippet(a["text"], query)})
        return out


if __name__ == "__main__":
    import sys
    eng = SearchEngine()
    q = " ".join(sys.argv[1:]) or "earthquake in Nepal"
    for m in METHODS:
        print(f"\n=== {m} ===")
        for r in eng.search(q, m, 5):
            print(f"{r['score']:.4f}  {r['title']}\n         {r['link']}")
