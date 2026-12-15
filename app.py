"""Groww Review Pulse: reviews -> themes -> weekly pulse + fee explainer -> approval-gated MCP actions."""
import json
from datetime import date
from pathlib import Path

import pandas as pd
import streamlit as st

from pulse.analyze import analyze
from pulse.generate import build_fee_explainer, build_pulse, doc_entry, email, theme_evidence, word_count

ROOT = Path(__file__).resolve().parent
DEFAULT_CSV = ROOT / "data" / "groww_reviews.csv"

st.set_page_config(page_title="Groww Review Pulse", page_icon="📊", layout="wide")
st.title("Groww Review Pulse")
st.caption("Raw Play Store reviews → themes → weekly product pulse + fee explainer → human approval → "
           "MCP actions (append to doc, create email draft). Nothing is sent automatically.")

# ---------------- Data ----------------
with st.sidebar:
    st.header("1 · Reviews data")
    src = st.radio("Source", ["Bundled CSV (8,000 reviews, 11 Oct–14 Dec 2026)", "Upload CSV", "Fetch latest from Play Store"])
    csv_path = DEFAULT_CSV
    if src == "Upload CSV":
        up = st.file_uploader("CSV with columns: date, rating, thumbs_up, text", type="csv")
        if up:
            csv_path = ROOT / "outputs" / "uploaded.csv"
            csv_path.parent.mkdir(exist_ok=True)
            csv_path.write_bytes(up.getvalue())
    elif src == "Fetch latest from Play Store":
        weeks = st.slider("Weeks", 8, 12, 10)
        if st.button("Fetch reviews"):
            from scripts.fetch_reviews import fetch
            with st.spinner("Fetching public reviews…"):
                csv_path = fetch(weeks=weeks, out=ROOT / "outputs" / "fetched.csv")
            st.session_state.fetched = str(csv_path)
        if "fetched" in st.session_state:
            csv_path = Path(st.session_state.fetched)
    week_of = st.text_input("Pulse date", date.today().strftime("%d %b %Y"))
    to_addr = st.text_input("Email draft recipient", "product-team@example.com")
    st.divider()
    st.caption("No reviewer names or IDs are used. Quotes are PII-scrubbed.")


@st.cache_data(show_spinner="Analysing reviews…")
def run(path: str, week_of: str):
    ins = analyze(path)
    pulse = build_pulse(ins, week_of)
    fee = build_fee_explainer(ins)
    return ins, pulse, fee, theme_evidence(ins)


ins, pulse_md, fee, evidence = run(str(csv_path), week_of)

# ---------------- Step 1 ----------------
st.header("Step 1 · Review intelligence")
c1, c2, c3, c4 = st.columns(4)
c1.metric("Reviews in window", f"{ins.n_total:,}")
c2.metric("Substantive (≥6 words)", f"{ins.n_substantive:,}")
c3.metric("Window", f"{ins.window[0][:6]} – {ins.window[1][:6]}")
c4.metric("Themes found", len(ins.themes))

left, right = st.columns([3, 2])
with left:
    st.subheader("Themes (max 5), ranked by issue reviews (1–3★)")
    t = ins.themes.copy()
    t["avg_rating"] = t.avg_rating.round(2)
    t["share"] = (t.share * 100).round(1).astype(str) + "%"
    t.insert(0, "top 3", ["⭐" if x in ins.top_themes else "" for x in t.theme])
    st.dataframe(t, hide_index=True, width="stretch")
    st.bar_chart(ins.themes.set_index("theme")["issue_reviews"], horizontal=True)
with right:
    st.subheader("Weekly trend · top 3 themes")
    st.line_chart(ins.weekly)
    st.subheader("Fee confusion detected")
    f = ins.fee_issue
    st.error(f"**{f['label']}**")
    st.write(f"{f['mentions']} reviews mention this fee; {f['visibility_mentions']} say charges weren't shown or "
             f"explained. Other fee signals: " + ", ".join(f"{k} {v}" for k, v in f["all_counts"].items()
                                                         if k != f["key"]))

st.subheader("3 real user quotes")
for q in ins.quotes:
    st.markdown(f"> “{q['text']}”  \n> — {q['rating']}★ · {q['date']} · {q['thumbs_up']} found helpful · *{q['theme']}*")

# ---------------- Steps 2 & 3 ----------------
a, b = st.columns(2)
with a:
    st.header("Step 2 · Weekly product pulse")
    st.caption(f"{word_count(pulse_md)} / 250 words")
    st.markdown(pulse_md)
    st.download_button("Download pulse (.md)", pulse_md, "weekly_pulse.md")
    with st.expander("🔎 Retrieved evidence per theme (BM25 over reviews → LLM context)"):
        st.caption("The most relevant 1–3★ reviews per top theme. If GEMINI_API_KEY is set, these are the only "
                   "reviews Gemini sees when sharpening the key observation.")
        for th, rs in evidence.items():
            st.markdown(f"**{th}**")
            for r in rs:
                st.markdown(f"- `{r['score']}` · {r['rating']}★ · {r['text'][:220]}")
with b:
    st.header("Step 3 · Fee explainer")
    st.markdown(fee["markdown"])
    st.download_button("Download explainer (.md)", fee["markdown"], "fee_explainer.md")
    with st.expander("🔎 How this explainer was retrieved (RAG)"):
        ret = fee["retrieval"]
        st.caption("Query = detected fee issue + users' own complaint sentences. BM25 ranks the official fact "
                   "chunks in data/fee_corpus.json; chunks below the threshold are dropped, and if none pass, "
                   "the workflow refuses. Bullets are the retrieved text verbatim, each cited.")
        st.markdown("**Query**")
        st.code(ret["query"], language=None)
        kept = {h["id"] for h in ret["hits"]}
        st.dataframe(pd.DataFrame([{**r, "used": "✅" if r["id"] in kept else ""} for r in ret["ranking"]]),
                     hide_index=True, width="stretch")

# ---------------- MCP actions (approval-gated) ----------------
st.header("Step 4 · MCP actions: requires your approval")
entry = doc_entry(ins, pulse_md, fee)
subject, body = email(ins, pulse_md, fee, week_of)

st.markdown("The **`groww-pulse-actions` MCP server** exposes two tools. Nothing runs until you approve the exact "
            "payloads below. The server also rejects any call without a valid approval token.")
p1, p2 = st.columns(2)
with p1:
    st.markdown("**Tool call 1 · `append_to_doc`**")
    st.json(entry, expanded=False)
with p2:
    st.markdown("**Tool call 2 · `create_email_draft`** (draft only, never sent)")
    st.text_input("Subject", subject, disabled=True)
    st.text_area("Body", body, height=220, disabled=True)

state = st.session_state.setdefault("approval", "pending")
if state == "pending":
    ok = st.checkbox("I have reviewed both payloads and approve these two actions.")
    col_a, col_r, col_t = st.columns([1, 1, 2])
    if col_a.button("✅ Approve & run MCP actions", type="primary", disabled=not ok):
        from pulse.mcp_client import run_approved_actions
        with st.spinner("Calling MCP server…"):
            st.session_state.mcp_result = run_approved_actions(entry, subject, body, to_addr)
        st.session_state.approval = "approved"
        st.rerun()
    if col_r.button("❌ Reject"):
        st.session_state.approval = "rejected"
        st.rerun()
    if col_t.button("🧪 Try calling the tools WITHOUT approval"):
        from pulse.mcp_client import run_without_approval
        st.session_state.unapproved = run_without_approval(entry, subject, body, to_addr)
    if "unapproved" in st.session_state:
        st.warning("Server response to an unapproved call:")
        st.json(st.session_state.unapproved)
elif state == "rejected":
    st.info("Rejected: no actions were taken.")
    if st.button("Start over"):
        st.session_state.approval = "pending"
        st.rerun()
else:
    res = st.session_state.mcp_result
    st.success("Approved. MCP tools executed.")
    st.json(res)
    notes = ROOT / "outputs" / "product_pulse_notes.md"
    if notes.exists():
        with st.expander("📄 Notes doc after append", expanded=True):
            st.markdown(notes.read_text(encoding="utf-8")[-6000:])
        st.download_button("Download notes doc", notes.read_text(encoding="utf-8"), "product_pulse_notes.md")
    drafts = sorted((ROOT / "outputs" / "email_drafts").glob("*.eml"))
    if drafts:
        st.download_button("Download email draft (.eml)", drafts[-1].read_bytes(), drafts[-1].name)
    if st.button("Run again"):
        st.session_state.approval = "pending"
        st.rerun()
