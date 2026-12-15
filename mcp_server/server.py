"""MCP server exposing the two approval-gated actions required by Milestone 5.

Tools
-----
append_to_doc(entry_json, approval_token)        -> appends one JSON+Markdown entry to the notes doc
create_email_draft(subject, body, approval_token) -> writes an RFC-822 .eml draft (never sent)

Approval gating is enforced HERE, not only in the UI: each call must carry an approval_token that the
client can only mint after a human clicks "Approve" (HMAC of the exact payload with a shared secret).
A missing/forged token, or a payload changed after approval, is rejected.

Run standalone (e.g. for Claude Desktop / MCP Inspector):  python -m mcp_server.server
"""
import hashlib
import hmac
import json
import os
from datetime import datetime
from email.message import EmailMessage
from pathlib import Path

from mcp.server.fastmcp import FastMCP

ROOT = Path(__file__).resolve().parent.parent
OUT = Path(os.getenv("PULSE_OUTPUT_DIR", ROOT / "outputs"))
NOTES = OUT / "product_pulse_notes.md"
DRAFTS = OUT / "email_drafts"
SECRET = os.getenv("PULSE_APPROVAL_SECRET", "local-dev-secret").encode()

mcp = FastMCP("groww-pulse-actions")


def sign(payload: str) -> str:
    """Approval token = HMAC-SHA256(secret, payload). Minted by the client only after human approval."""
    return hmac.new(SECRET, payload.encode(), hashlib.sha256).hexdigest()


def _check(payload: str, token: str):
    if not token or not hmac.compare_digest(sign(payload), token):
        raise PermissionError("Rejected: action not approved by a human (missing or invalid approval_token).")


@mcp.tool()
def append_to_doc(entry_json: str, approval_token: str) -> str:
    """Append a weekly pulse entry to the shared notes doc. Requires human approval_token.

    entry_json must contain: date, top_themes, weekly_pulse, identified_fee_issue,
    explanation_bullets, source_links.
    """
    _check(entry_json, approval_token)
    entry = json.loads(entry_json)
    required = ["date", "top_themes", "weekly_pulse", "identified_fee_issue", "explanation_bullets", "source_links"]
    missing = [k for k in required if k not in entry]
    if missing:
        raise ValueError(f"entry missing fields: {missing}")

    OUT.mkdir(parents=True, exist_ok=True)
    new = not NOTES.exists()
    with NOTES.open("a", encoding="utf-8") as f:
        if new:
            f.write("# Groww: Weekly Product Pulse log\n\nAppended by the `groww-pulse-actions` MCP server "
                    "after human approval.\n")
        f.write(f"\n---\n\n## Entry · {entry['date']}\n\n")
        f.write(f"**Top themes:** {', '.join(entry['top_themes'])}\n\n")
        f.write(f"**Identified fee issue:** {entry['identified_fee_issue']}\n\n")
        f.write("### Weekly pulse\n\n" + entry["weekly_pulse"].strip() + "\n\n")
        f.write("### Fee explanation\n\n" + "\n".join(f"- {b}" for b in entry["explanation_bullets"]) + "\n\n")
        f.write("**Sources:** " + " · ".join(entry["source_links"]) + "\n\n")
        f.write("<details><summary>Raw JSON</summary>\n\n```json\n" + json.dumps(entry, indent=2, ensure_ascii=False)
                + "\n```\n</details>\n")
    return f"Appended entry for {entry['date']} to {NOTES.relative_to(ROOT) if NOTES.is_relative_to(ROOT) else NOTES}"


@mcp.tool()
def create_email_draft(subject: str, body: str, approval_token: str, to: str = "product-team@example.com") -> str:
    """Create an email DRAFT (.eml). It is never sent. Requires human approval_token."""
    _check(json.dumps({"subject": subject, "body": body, "to": to}, sort_keys=True), approval_token)
    DRAFTS.mkdir(parents=True, exist_ok=True)
    msg = EmailMessage()
    msg["Subject"] = subject
    msg["To"] = to
    msg["From"] = "pulse-bot@example.com"
    msg["X-Unsent"] = "1"  # opens as an editable draft in Outlook / Apple Mail
    msg.set_content(body)
    path = DRAFTS / f"draft_{datetime.now():%Y%m%d_%H%M%S}.eml"
    path.write_bytes(bytes(msg))
    return f"Draft saved (not sent): {path.name}"


if __name__ == "__main__":
    mcp.run()
