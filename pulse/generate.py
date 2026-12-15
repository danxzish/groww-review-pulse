"""Steps 2-3: Weekly product pulse (<=250 words) + fee explainer (<=6 bullets, 2 official links).

Deterministic templates fill every number from the analysis, so nothing is invented.
The fee explainer is retrieval-grounded: BM25 retrieves fact chunks from official Groww pages
(`pulse/retriever.py`) and the explainer uses ONLY those chunks, each bullet citing its source.
If GEMINI_API_KEY is set, Gemini may rewrite the 'key observation' sentence, with retrieved
reviews as its evidence; the result is rejected (template kept) if it adds numbers that aren't
in the context or breaks the word cap.
"""
import json
import os
import re
from datetime import date
from pathlib import Path

from pulse.analyze import scrub
from pulse.retriever import load_fee_corpus, retrieve_fee_facts, retrieve_reviews

DATA = Path(__file__).resolve().parent.parent / "data"

ACTIONS = {
    "App performance & order execution":
        "Fix the India/US stock search mix-up and harden order/TPIN flows for volatile sessions.",
    "Customer support & issue resolution":
        "Show ticket status with an expected resolution time; escalate repeat contacts to a human agent.",
    "Fees, brokerage & hidden charges":
        "Show an all-in charges breakdown (brokerage, DP, STT, GST) before order confirmation, plus net P&L after charges.",
    "Withdrawals, payments & account/KYC":
        "Add a withdrawal/add-money timeline tracker with proactive delay alerts.",
    "Ease of use & features":
        "Restore removed watchlist features and publish a changelog when features change.",
}

OBS_SHORT = {
    "App performance & order execution": "order and app stability",
    "Customer support & issue resolution": "slow, scripted support",
    "Fees, brokerage & hidden charges": "charges that aren't visible before or after a trade",
    "Withdrawals, payments & account/KYC": "delayed withdrawals and funding",
    "Ease of use & features": "removed features",
}


def word_count(md: str) -> int:
    text = re.sub(r"[#*>_`|-]", " ", md)
    return len(text.split())


def build_pulse(ins, week_of: str | None = None) -> str:
    week_of = week_of or date.today().strftime("%d %b %Y")
    t = ins.themes.set_index("theme")
    lines = [f"## Groww Weekly Product Pulse · {week_of}",
             f"*{ins.n_substantive:,} substantive Play Store reviews, {ins.window[0]}–{ins.window[1]}*",
             "", "**Top themes (by reviews rated 1–3)**"]
    for i, th in enumerate(ins.top_themes, 1):
        r = t.loc[th]
        lines.append(f"{i}. **{th}**: {int(r.issue_reviews)} issue reviews, avg rating {r.avg_rating:.1f}★")
    lines += ["", "**What users say**"]
    for q in ins.quotes:
        lines.append(f"> \"{q['text']}\" ({q['rating']}★, {q['date']})")
    f = ins.fee_issue
    obs = (f"Frustration is concentrated in {OBS_SHORT[ins.top_themes[0]]} and {OBS_SHORT[ins.top_themes[1]]}. "
           f"The clearest fixable signal is fees: {f['mentions']} reviews complain about brokerage/DP charges, "
           f"and {f['visibility_mentions']} say charges weren't shown or explained, so a trade that looks "
           f"profitable pays out less.")
    lines += ["", "**Key observation**", _maybe_llm_obs(obs, ins)]
    lines += ["", "**Action ideas**"]
    acts = [ACTIONS[th] for th in ins.top_themes]
    if "Fees, brokerage & hidden charges" not in ins.top_themes:
        acts[-1] = ACTIONS["Fees, brokerage & hidden charges"]
    lines += [f"{i}. {a}" for i, a in enumerate(acts[:3], 1)]
    md = "\n".join(lines)
    assert word_count(md) <= 250, f"pulse too long: {word_count(md)} words"
    return md


def _short(text: str, max_words: int = 24) -> str:
    """Shorten a quote at a sentence boundary when possible (keeps the user's words verbatim)."""
    sents = re.split(r"(?<=[.!?])\s+", text)
    out = sents[0]
    for s in sents[1:]:
        if len((out + " " + s).split()) > max_words:
            break
        out += " " + s
    words = out.split()
    return out if len(words) <= max_words else " ".join(words[:max_words]) + "…"


def _maybe_llm_obs(obs: str, ins) -> str:
    key = os.getenv("GEMINI_API_KEY")
    if not key:
        return obs
    try:
        from google import genai
        client = genai.Client(api_key=key)
        facts = json.dumps({"themes": ins.themes.to_dict("records"), "fee_issue": ins.fee_issue["label"],
                            "fee_mentions": ins.fee_issue["mentions"]}, default=str)
        evidence = "\n".join(f"- [{th}] {r['text'][:300]}" for th, rs in theme_evidence(ins).items() for r in rs)
        resp = client.models.generate_content(
            model=os.getenv("GEMINI_MODEL", "gemini-flash-latest"),
            contents=f"FACTS: {facts}\nRETRIEVED REVIEWS:\n{evidence}\nDRAFT: {obs}\nRewrite DRAFT as a sharper "
                     f"2-sentence key observation for a product team, grounded in the retrieved reviews. "
                     f"Use only numbers from FACTS. No advice to users. Max 50 words.",
            config={"temperature": 0.2, "max_output_tokens": 120})
        new = (resp.text or "").strip()
        allowed = set(re.findall(r"\d+(?:\.\d+)?", facts + obs))
        if new and len(new.split()) <= 50 and set(re.findall(r"\d+(?:\.\d+)?", new)) <= allowed:
            return new
    except Exception:
        pass
    return obs


def theme_evidence(ins, k: int = 3) -> dict:
    """Retrieve the k most relevant low-rated reviews per top theme (grounding context for the LLM)."""
    if getattr(ins, "reviews", None) is None:
        return {}
    out = {}
    for th in ins.top_themes:
        pool = ins.reviews[ins.reviews.theme == th]
        out[th] = [{**r, "text": scrub(r["text"])} for r in retrieve_reviews(pool, f"{th} {OBS_SHORT[th]}", k)]
    return out


def build_fee_explainer(ins) -> dict:
    """Retrieve -> ground -> cite. Bullets are the retrieved official facts, never generated text."""
    corpus = load_fee_corpus()
    ret = retrieve_fee_facts(ins.fee_issue, k=6, corpus=corpus)
    if ret["refused"]:
        raise KeyError(f"No official facts retrieved for fee issue '{ins.fee_issue['key']}' "
                       f"(best score {ret['best']:.1f}). Add verified chunks to data/fee_corpus.json.")
    hits = sorted(ret["hits"], key=lambda h: h["order"])          # retrieved set, in reading order
    src_ids = list(dict.fromkeys(h["source"] for h in hits))[:2]   # brief: 2 official links
    hits = [h for h in hits if h["source"] in src_ids]
    num = {sid: i for i, sid in enumerate(src_ids, 1)}
    sources = [corpus["sources"][sid]["url"] for sid in src_ids]
    bullets = [f"{h['text']} [{num[h['source']]}]" for h in hits]
    title = corpus["titles"].get(ins.fee_issue["key"], ins.fee_issue["label"])
    md = "\n".join([f"## {title}", "",
                    f"*Why this note: {ins.fee_issue['mentions']} recent reviews show confusion about "
                    f"{ins.fee_issue['label'][0].lower() + ins.fee_issue['label'][1:]}.*", ""]
                   + [f"- {b}" for b in bullets]
                   + ["", "**Official sources:** " + " · ".join(f"[{i}] {u}" for i, u in enumerate(sources, 1)),
                      f"**Last checked:** {corpus['last_checked']}"])
    return {"title": title, "bullets": bullets, "sources": sources, "last_checked": corpus["last_checked"],
            "markdown": md, "retrieval": ret}


def doc_entry(ins, pulse_md: str, fee: dict, day: str | None = None) -> dict:
    """Exact schema required by the brief for the 'append to doc' action."""
    return {
        "date": day or date.today().isoformat(),
        "top_themes": ins.top_themes,
        "weekly_pulse": pulse_md,
        "identified_fee_issue": ins.fee_issue["label"],
        "explanation_bullets": fee["bullets"],
        "source_links": fee["sources"],
    }


def email(ins, pulse_md: str, fee: dict, day: str | None = None) -> tuple[str, str]:
    day = day or date.today().strftime("%d %b %Y")
    subject = f"Weekly Product Pulse + Customer Clarification — {day}"
    snippet = "\n".join(f"• {b}" for b in fee["bullets"])
    plain_pulse = re.sub(r"[*#>]", "", pulse_md).replace("\n\n", "\n").strip()
    body = (f"Hi team,\n\nHere is this week's product pulse and a reusable support snippet.\n\n"
            f"=== WEEKLY PRODUCT PULSE ===\n{plain_pulse}\n\n"
            f"=== SUPPORT SNIPPET: {fee['title']} (copy-paste ready) ===\n"
            f"Hi! Here's how charges on stock orders work on Groww:\n{snippet}\n"
            f"Sources: " + " | ".join(f"[{i}] {u}" for i, u in enumerate(fee["sources"], 1))
            + f"\nLast checked: {fee['last_checked']}\n\n"
            f"— Generated by the Groww Review Pulse workflow (draft, not sent)")
    return subject, body
