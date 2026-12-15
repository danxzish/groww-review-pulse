"""Step 1: Review intelligence layer.

- Clean + keep substantive reviews (>= 6 words) inside the analysis window (8-12 weeks).
- Cluster into <= 5 product themes with a seeded lexicon classifier (transparent, reproducible);
  an unsupervised NMF pass is kept as a sanity check (see `nmf_check`).
- Rank themes by volume -> top 3.
- Pick 3 real user quotes (most-upvoted, readable, PII-scrubbed) from the top themes.
- Detect the most frequent fee/charge confusion inside the 'Fees & charges' theme.
"""
import re
import warnings
from dataclasses import dataclass, field

import pandas as pd

warnings.filterwarnings("ignore", message="This pattern is interpreted as a regular expression")

# ---- Themes (max 5). Order = tie-break priority. ------------------------------------------------
THEMES = {
    "Customer support & issue resolution": r"customer (care|support|service)|\bsupport\b|no (response|reply)|"
        r"not respond|ticket|complain|helpline|call ?back|agent|scripted|unresolved|resolve",
    "Fees, brokerage & hidden charges": r"charg|\bfees?\b|brokerage|hidden|\bdp\b|deduct|commission|"
        r"\bmtf\b|interest|pledge|penalt|\bgst\b|\bstt\b|costly|expensive",
    "App performance & order execution": r"slow|lag|crash|bug|glitch|hang|freez|not (working|loading|opening)|"
        r"server|down\b|loading|stuck|order (not|is not|didn|did not)|execut|stop ?loss|\bsl\b|delay|"
        r"log ?out|otp|tpin|volatil",
    "Withdrawals, payments & account/KYC": r"withdraw|refund|credit(ed)?|add(ed|ing)? money|payment|upi|"
        r"bank|settle|kyc|aadha?r|\bpan\b|account (block|freez|clos|open)|verification|us stock",
    "Ease of use & features": r"easy|simple|user ?friendly|interface|\bui\b|beginner|feature|chart|design|"
        r"smooth|clean|option to|please add|bring|widget|font|dark mode",
}

# ---- Fee sub-issues searched inside the fee theme -----------------------------------------------
FEE_ISSUES = {
    "brokerage_dp": {
        "label": "Brokerage & DP charges on stock orders not visible upfront (net amount lower than expected)",
        "pattern": r"brokerage|hidden (charge|cost|fee)|\bdp\b|per.?order charge|₹ ?5\b|rs\.? ?5\b|"
                   r"charges? (are |is )?(too |very |so )?(high|costly)|high charges|charges and fee|"
                   r"total (deductions?|charges)|contract note|charges?.{0,40}(not|never|n.t).{0,20}(show|display|visible)|"
                   r"(show|display).{0,30}(overall |total |all )?charges",
    },
    "mtf_pledge": {
        "label": "MTF interest and pledge/unpledge charges",
        "pattern": r"\bmtf\b|pledge|margin interest|interest",
    },
    "fno_charges": {
        "label": "F&O / intraday charges and auto square-off fees",
        "pattern": r"f&o|\bfno\b|option|intraday|square.?off",
    },
    "modification_fee": {
        "label": "Account detail modification fee",
        "pattern": r"changing details|modification|change (my )?(details|bank|address|nominee)",
    },
}

PII = [
    (re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+"), "[email]"),
    (re.compile(r"(?<!\d)(?:\+?91[\s-]?)?[6-9]\d{9}(?!\d)"), "[phone]"),
    (re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b"), "[PAN]"),
    (re.compile(r"\b\d{9,18}\b"), "[number]"),
]


def scrub(text: str) -> str:
    for pat, rep in PII:
        text = pat.sub(rep, text)
    return text


@dataclass
class Insights:
    window: tuple
    n_total: int
    n_substantive: int
    rating_dist: dict
    themes: pd.DataFrame          # theme, reviews, share, avg_rating, neg_share
    top_themes: list
    quotes: list                  # dicts: theme, rating, date, thumbs, text
    fee_issue: dict               # key, label, mentions, share_of_fee_theme, examples
    weekly: pd.DataFrame = field(default=None)
    reviews: pd.DataFrame = field(default=None)   # themed substantive reviews: the retrieval pool


def load(path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["text"] = df["text"].fillna("").astype(str).str.replace(r"\s+", " ", regex=True).str.strip()
    df["date"] = pd.to_datetime(df["date"])
    df["words"] = df["text"].str.split().str.len()
    return df


def classify(text: str) -> str | None:
    t = text.lower()
    scores = {name: len(re.findall(p, t)) for name, p in THEMES.items()}
    best = max(scores, key=scores.get)
    return best if scores[best] > 0 else None


def _sentence_trim(text: str, max_words: int = 40) -> str:
    sents = re.split(r"(?<=[.!?])\s+", text)
    out = ""
    for s in sents:
        if len((out + " " + s).split()) > max_words and out:
            break
        out = (out + " " + s).strip()
    if len(out.split()) > max_words:
        out = " ".join(out.split()[:max_words]) + "…"
    return out


def _focus(text: str, pattern: str, max_words: int = 28) -> str:
    """Return the user's own sentence(s) that carry the theme signal (verbatim, never paraphrased)."""
    sents = [x for x in re.split(r"(?<=[.!?])\s+", text) if x]
    idx = next((i for i, x in enumerate(sents) if re.search(pattern, x, re.I)), 0)
    out = sents[idx]
    for nxt in sents[idx + 1:]:
        if len((out + " " + nxt).split()) > max_words:
            break
        out += " " + nxt
    w = out.split()
    return out if len(w) <= max_words else " ".join(w[:max_words]) + "…"


VISIBILITY = (r"(not|never|n.t|without)\W+(\w+\W+){0,4}(show|display|visible|disclos|mention|explain)|"
              r"hidden (charge|cost|fee)|(show|display)\w*\W+(\w+\W+){0,4}charges|contract note|surprise|"
              r"less than|realis|confus")


def pick_quotes(df, top_themes, k=3):
    quotes = []
    for theme in top_themes[:k]:
        pool = df[(df.theme == theme) & (df.rating <= 3) & df.words.between(15, 90)]
        if theme.startswith("Fees"):
            pool = pool[pool.text.str.contains(FEE_ISSUES["brokerage_dp"]["pattern"], case=False, regex=True)] \
                if not pool.empty else pool
        if pool.empty:
            pool = df[df.theme == theme]
        row = pool.sort_values(["thumbs_up", "words"], ascending=[False, True]).iloc[0]
        pat = FEE_ISSUES["brokerage_dp"]["pattern"] if theme.startswith("Fees") else THEMES[theme]
        quotes.append({"theme": theme, "rating": int(row.rating), "date": row.date.strftime("%d %b %Y"),
                       "thumbs_up": int(row.thumbs_up), "text": scrub(_focus(row.text, pat))})
    return quotes


def detect_fee_issue(df):
    fee = df[df.theme == "Fees, brokerage & hidden charges"]
    # also count fee mentions that were classified under another dominant theme
    fee_any = df[df.text.str.contains(THEMES["Fees, brokerage & hidden charges"], case=False, regex=True)]
    counts = {}
    for key, spec in FEE_ISSUES.items():
        m = fee_any.text.str.contains(spec["pattern"], case=False, regex=True)
        counts[key] = int(m.sum())
    best = max(counts, key=counts.get)
    ex = fee_any[fee_any.text.str.contains(FEE_ISSUES[best]["pattern"], case=False, regex=True)]
    visibility = int(ex.text.str.contains(VISIBILITY, case=False, regex=True).sum())
    ex = ex[ex.rating <= 3].sort_values("thumbs_up", ascending=False)
    pat = re.compile(FEE_ISSUES[best]["pattern"], re.I)
    trimmed = [_sentence_trim(t, 30) for t in ex.text]
    trimmed = [t for t in trimmed if pat.search(t)][:3]
    return {
        "key": best,
        "label": FEE_ISSUES[best]["label"],
        "mentions": counts[best],
        "visibility_mentions": visibility,
        "all_counts": counts,
        "fee_theme_reviews": int(len(fee)),
        "fee_mentions_any_theme": int(len(fee_any)),
        "examples": [scrub(t) for t in trimmed],
    }


def analyze(path, min_words=6, weeks=12) -> Insights:
    df = load(path)
    end = df.date.max()
    start = max(df.date.min(), end - pd.Timedelta(weeks=weeks))
    df = df[df.date >= start]
    n_total = len(df)
    rating_dist = df.rating.value_counts().sort_index().to_dict()
    sub = df[df.words >= min_words].copy()
    sub["theme"] = sub.text.map(classify)
    tagged = sub.dropna(subset=["theme"])

    g = tagged.groupby("theme").agg(reviews=("text", "size"), avg_rating=("rating", "mean"),
                                    issue_reviews=("rating", lambda r: int((r <= 3).sum())))
    g["share"] = g.reviews / len(sub)
    # Rank by ISSUE volume (reviews rated 1-3): the pulse is about what's going wrong, not praise.
    g = g.sort_values(["issue_reviews", "reviews"], ascending=False).reset_index()
    top = g.theme.head(3).tolist()

    tagged = tagged.assign(week=tagged.date.dt.to_period("W").dt.start_time)
    weekly = tagged[tagged.theme.isin(top)].pivot_table(index="week", columns="theme", values="text",
                                                        aggfunc="size", fill_value=0)
    return Insights(
        window=(start.strftime("%d %b %Y"), end.strftime("%d %b %Y")),
        n_total=n_total, n_substantive=len(sub), rating_dist=rating_dist,
        themes=g, top_themes=top, quotes=pick_quotes(tagged, top), fee_issue=detect_fee_issue(sub),
        weekly=weekly, reviews=tagged[["date", "rating", "thumbs_up", "text", "theme"]].reset_index(drop=True),
    )


def nmf_check(path, k=6):
    """Unsupervised sanity check: top terms per NMF topic (used in README to justify seeded themes)."""
    import numpy as np
    from sklearn.decomposition import NMF
    from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
    df = load(path)
    df = df[df.words >= 6]
    stop = list(ENGLISH_STOP_WORDS) + ["app", "groww", "grow", "good", "nice", "best", "great", "use", "using"]
    v = TfidfVectorizer(stop_words=stop, ngram_range=(1, 2), min_df=4, max_df=0.4, sublinear_tf=True)
    X = v.fit_transform(df.text)
    m = NMF(k, random_state=0, init="nndsvda", max_iter=500).fit(X)
    terms = np.array(v.get_feature_names_out())
    return [", ".join(terms[c.argsort()[-8:][::-1]]) for c in m.components_]
