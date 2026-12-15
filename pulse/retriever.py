"""Retrieval layer (the "R" in RAG). Dependency-free BM25, used in two places:

1. Fee explainer: the detected fee issue + the users' own complaint text form the query; BM25
   retrieves the matching fact chunks from `data/fee_corpus.json` (official Groww pages only).
   The explainer is written ONLY from the retrieved chunks, and each bullet cites its source.
   If nothing scores above the threshold, the workflow refuses instead of guessing.
2. Review evidence: for each top theme, BM25 retrieves the most relevant reviews, which become
   the grounding context for the optional Gemini rewrite of the key observation.
"""
import json
import math
import re
from collections import Counter
from pathlib import Path

DATA = Path(__file__).resolve().parent.parent / "data"

STOP = set("""a an and are as at be been but by for from has have i in is it its me my of on or our so that the
their them there this to was we were will with you your they not no can do does did just very also all any
app groww its it's i'm im""".split())

# Light query expansion: map everyday complaint words to the vocabulary used on official pages.
SYNONYMS = {
    "hidden": ["charges", "see"], "deduct": ["charges"], "deducted": ["charges"], "deduction": ["charges"],
    "deductions": ["charges"], "fee": ["charges"], "fees": ["charges"], "cut": ["charges"],
    "show": ["see"], "shown": ["see"], "display": ["see"], "displayed": ["see"], "visible": ["see"],
    "upfront": ["see"], "sell": ["sell", "delivery"], "selling": ["sell", "delivery"], "sold": ["sell"],
    "buy": ["buy", "order"], "trade": ["order"], "trades": ["order"], "tax": ["gst", "stt"],
    "taxes": ["gst", "stt"], "margin": ["mtf"], "leverage": ["mtf"],
}


def tokenize(text: str) -> list[str]:
    toks = re.findall(r"[a-z0-9]+", text.lower().replace("₹", " "))
    out = []
    for t in toks:
        if t in STOP or len(t) < 2:
            continue
        for s in ("ing", "ed", "es", "s"):           # crude stemmer, good enough for short chunks
            if len(t) > 4 and t.endswith(s):
                t = t[: -len(s)]
                break
        out.append(t)
    return out


def expand(tokens: list[str]) -> list[str]:
    out = list(tokens)
    for t in tokens:
        out += [x for syn in SYNONYMS.get(t, []) for x in tokenize(syn)]
    return out


class BM25:
    def __init__(self, docs: list[str], k1: float = 1.4, b: float = 0.6):
        self.toks = [tokenize(d) for d in docs]
        self.k1, self.b = k1, b
        self.avgdl = sum(map(len, self.toks)) / max(len(self.toks), 1)
        df = Counter(t for d in self.toks for t in set(d))
        n = len(self.toks)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def scores(self, query_tokens: list[str]) -> list[float]:
        q = Counter(query_tokens)
        out = []
        for d in self.toks:
            tf, dl, s = Counter(d), len(d), 0.0
            for t, qf in q.items():
                if t in tf:
                    num = tf[t] * (self.k1 + 1)
                    den = tf[t] + self.k1 * (1 - self.b + self.b * dl / self.avgdl)
                    s += self.idf[t] * num / den * (1 + math.log(qf))   # dampened query-term frequency
            out.append(s)
        return out


# ---------------------------------------------------------------- fee facts
def load_fee_corpus(path: Path | None = None) -> dict:
    return json.loads((path or DATA / "fee_corpus.json").read_text(encoding="utf-8"))


# Metadata boost (like the scheme boost in Milestone 4): chunks whose product scope matches the
# detected fee issue rank higher, so stock-order charges don't pull in MTF facts.
ISSUE_SCOPE = {"brokerage_dp": "stocks", "mtf_pledge": "mtf"}
SCOPE_BOOST = 1.5

MIN_SCORE = 4.5      # absolute floor: below this, the corpus doesn't cover the issue -> refuse (F&O scores ~3.5)
REL_CUTOFF = 0.35    # keep chunks scoring >= 35% of the best chunk


def build_fee_query(fee_issue: dict) -> str:
    """Query = detected issue label + the users' own complaint sentences (query expansion from reviews)."""
    return " ".join([fee_issue["label"], *fee_issue.get("examples", [])])


def retrieve_fee_facts(fee_issue: dict, k: int = 6, corpus: dict | None = None) -> dict:
    corpus = corpus or load_fee_corpus()
    chunks = corpus["chunks"]
    bm = BM25([c["text"] for c in chunks])
    query = build_fee_query(fee_issue)
    scope = ISSUE_SCOPE.get(fee_issue.get("key"))
    scores = [s * (SCOPE_BOOST if scope and c.get("scope") == scope else 1.0)
              for c, s in zip(chunks, bm.scores(expand(tokenize(query))))]
    ranked = sorted(zip(chunks, scores), key=lambda x: -x[1])
    best = ranked[0][1] if ranked else 0.0
    if best < MIN_SCORE:
        return {"query": query, "hits": [], "best": best, "refused": True}
    hits = [{**c, "score": round(s, 2)} for c, s in ranked if s >= max(MIN_SCORE, REL_CUTOFF * best)][:k]
    return {"query": query, "hits": hits, "best": round(best, 2), "refused": False,
            "ranking": [{"id": c["id"], "score": round(s, 2)} for c, s in ranked]}


# ---------------------------------------------------------------- review evidence
def retrieve_reviews(df, query: str, k: int = 5, max_rating: int = 3) -> list[dict]:
    """Top-k reviews (rated <= max_rating) most relevant to `query`. df needs text, rating, date columns."""
    pool = df[df.rating <= max_rating].reset_index(drop=True)
    if pool.empty:
        return []
    bm = BM25(pool.text.tolist())
    scores = bm.scores(expand(tokenize(query)))
    top = sorted(range(len(scores)), key=lambda i: -scores[i])[:k]
    return [{"text": pool.text[i], "rating": int(pool.rating[i]), "score": round(scores[i], 2)}
            for i in top if scores[i] > 0]
