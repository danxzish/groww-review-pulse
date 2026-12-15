"""Fetch recent public Groww reviews from Google Play (no reviewer names/IDs kept).

Usage:  python -m scripts.fetch_reviews --weeks 10 --out data/groww_reviews.csv
"""
import argparse
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

APP_ID = "com.nextbillion.groww"


def fetch(weeks: int = 10, out: Path = Path("data/groww_reviews.csv"), max_reviews: int = 10000) -> Path:
    from google_play_scraper import Sort, reviews

    cutoff = datetime.now(timezone.utc) - timedelta(weeks=weeks)
    rows, token = [], None
    while len(rows) < max_reviews:
        batch, token = reviews(APP_ID, lang="en", country="in", sort=Sort.NEWEST, count=200,
                               continuation_token=token)
        if not batch:
            break
        for r in batch:
            at = r["at"].replace(tzinfo=timezone.utc)
            if at < cutoff:
                token = None
                break
            rows.append({"date": at.date().isoformat(), "rating": r["score"], "thumbs_up": r["thumbsUpCount"],
                         "app_version": r.get("reviewCreatedVersion") or "", "text": r["content"]})
        if token is None:
            break
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--weeks", type=int, default=10)
    ap.add_argument("--out", default="data/groww_reviews.csv")
    a = ap.parse_args()
    print(fetch(a.weeks, Path(a.out)))
