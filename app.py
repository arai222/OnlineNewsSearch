import datetime as dt
import streamlit as st
from search_engine import SearchEngine, METHODS

st.set_page_config(page_title="Nepal News Search",
                   page_icon="📰", layout="wide")

LABELS = {"tfidf": "TF-IDF (keyword)", "bm25": "BM25 (keyword)",
          "semantic": "Semantic (embeddings)", "hybrid": "Hybrid (BM25 + semantic, RRF)"}
EXAMPLES = ["Kathmandu air pollution", "natural disasters killing people",
            "hydropower electricity export", "Nepal cricket team match"]


@st.cache_resource(show_spinner="Building search index (first run takes a few minutes)…")
def get_engine():
    return SearchEngine()


eng = get_engine()
dates = sorted(a["date"][:10] for a in eng.articles)
dmin, dmax = dt.date.fromisoformat(dates[0]), dt.date.fromisoformat(dates[-1])

st.title("📰 Nepal News Search")
st.caption(
    f"{len(eng.articles)} OnlineKhabar English articles · {dmin} to {dmax}")

with st.sidebar:
    st.header("Settings")
    method = st.selectbox("Search method", METHODS,
                          index=3, format_func=LABELS.get)
    compare = st.checkbox("Compare all methods side by side")
    k = st.slider("Number of results", 3, 10, 10)
    use_dates = st.checkbox("Filter by date")
    if use_dates:
        rng = st.date_input("Date range", (dmin, dmax),
                            min_value=dmin, max_value=dmax)
    with st.expander("How the methods work"):
        st.markdown(
            "- **TF-IDF / BM25**: match the words in your query.\\n"
            "- **Semantic**: matches meaning using sentence embeddings.\\n"
            "- **Hybrid**: fuses BM25 and semantic rankings with reciprocal rank fusion.")

if "q" not in st.session_state:
    st.session_state.q = ""
cols = st.columns(len(EXAMPLES))
for c, ex in zip(cols, EXAMPLES):
    if c.button(ex, use_container_width=True):
        st.session_state.q = ex
query = st.text_input("Search query", key="q",
                      placeholder="e.g. floods in Kathmandu")


def run(m):
    res = eng.search(query, m, 100 if use_dates else k)
    if use_dates and len(rng) == 2:
        lo, hi = (d.isoformat() for d in rng)
        res = [r for r in res if lo <= r["date"] <= hi]
    return res[:k]


def show(results):
    if not results:
        st.info("No results found.")
    for i, r in enumerate(results, 1):
        st.markdown(f"**{i}. [{r['title']}]({r['link']})**  \n"
                    f"<small>{r['date']} · score {r['score']}</small>", unsafe_allow_html=True)
        st.write(r["snippet"])


if query:
    if compare:
        for col, m in zip(st.columns(len(METHODS)), METHODS):
            with col:
                st.subheader(m)
                show(run(m))
    else:
        show(run(method))
