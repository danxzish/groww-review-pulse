"""Steps 2-3: Weekly product pulse (<=250 words) + fee explainer (<=6 bullets, 2 official links).

Deterministic templates fill every number from the analysis, so nothing is invented.
If GEMINI_API_KEY is set, Gemini may rewrite the 'key observation' sentence; the result is
rejected (template kept) if it adds numbers that aren't in the insights or breaks the word cap.
"""
import json
import os
import re
from datetime import date
from pathlib import Path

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
        resp = client.models.generate_content(
            model=os.getenv("GEMINI_MODEL", "gemini-flash-latest"),
            contents=f"FACTS: {facts}\nDRAFT: {obs}\nRewrite DRAFT as a sharper 2-sentence key observation for a "
                     f"product team. Use only numbers from FACTS. No advice to users. Max 50 words.",
            config={"temperature": 0.2, "max_output_tokens": 120})
        new = (resp.text or "").strip()
        allowed = set(re.findall(r"\d+(?:\.\d+)?", facts + obs))
        if new and len(new.split()) <= 50 and set(re.findall(r"\d+(?:\.\d+)?", new)) <= allowed:
            return new
    except Exception:
        pass
    return obs


def build_fee_explainer(ins) -> dict:
    kb = json.loads((DATA / "fee_kb.json").read_text(encoding="utf-8"))
    entry = kb["fees"].get(ins.fee_issue["key"])
    if not entry:
        raise KeyError(f"No verified explainer for fee issue '{ins.fee_issue['key']}'. Add it to data/fee_kb.json.")
    bullets = entry["bullets"][:6]
    md = "\n".join([f"## {entry['title']}", "",
                    f"*Why this note: {ins.fee_issue['mentions']} recent reviews show confusion about "
                    f"{ins.fee_issue['label'][0].lower() + ins.fee_issue['label'][1:]}.*", ""]
                   + [f"- {b}" for b in bullets]
                   + ["", "**Official sources:** " + " · ".join(entry["sources"][:2]),
                      f"**Last checked:** {kb['last_checked']}"])
    return {"title": entry["title"], "bullets": bullets, "sources": entry["sources"][:2],
            "last_checked": kb["last_checked"], "markdown": md}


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
            f"Sources: {fee['sources'][0]} | {fee['sources'][1]}\nLast checked: {fee['last_checked']}\n\n"
            f"— Generated by the Groww Review Pulse workflow (draft, not sent)")
    return subject, body
