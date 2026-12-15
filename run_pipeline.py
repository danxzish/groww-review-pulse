"""CLI version of the workflow with a terminal approval prompt.

Usage:  python run_pipeline.py [--csv data/groww_reviews.csv] [--date "14 Dec 2026"]
"""
import argparse
import json
from pathlib import Path

from pulse.analyze import analyze
from pulse.generate import build_fee_explainer, build_pulse, doc_entry, email, word_count
from pulse.mcp_client import run_approved_actions

ap = argparse.ArgumentParser()
ap.add_argument("--csv", default="data/groww_reviews.csv")
ap.add_argument("--date", default=None)
ap.add_argument("--to", default="product-team@example.com")
a = ap.parse_args()

ins = analyze(a.csv)
pulse = build_pulse(ins, a.date)
fee = build_fee_explainer(ins)
out = Path("outputs")
out.mkdir(exist_ok=True)
(out / "weekly_pulse.md").write_text(pulse, encoding="utf-8")
(out / "fee_explainer.md").write_text(fee["markdown"], encoding="utf-8")
(out / "insights.json").write_text(json.dumps({
    "window": ins.window, "n_total": ins.n_total, "n_substantive": ins.n_substantive,
    "themes": ins.themes.to_dict("records"), "top_themes": ins.top_themes, "quotes": ins.quotes,
    "fee_issue": ins.fee_issue}, indent=2, ensure_ascii=False, default=str), encoding="utf-8")

print(pulse, f"\n[{word_count(pulse)} words]\n\n", fee["markdown"], sep="")
entry = doc_entry(ins, pulse, fee)
subject, body = email(ins, pulse, fee, a.date)
print("\n" + "=" * 70 + "\nPENDING MCP ACTIONS\n 1. append_to_doc  -> outputs/product_pulse_notes.md\n"
      f" 2. create_email_draft -> to {a.to}, subject: {subject}\n" + "=" * 70)
if input("Approve both actions? Type 'approve' to continue: ").strip().lower() == "approve":
    print(json.dumps(run_approved_actions(entry, subject, body, a.to), indent=2))
else:
    print("Not approved: no actions taken.")
