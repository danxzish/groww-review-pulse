"""MCP client used by the app: launches the MCP server over stdio and calls its tools.

Only `run_approved_actions` performs actions, and it mints approval tokens itself, so the UI must
call it exclusively from the "Approve" button handler.
"""
import asyncio
import json
import sys
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from mcp_server.server import sign

ROOT = Path(__file__).resolve().parent.parent


def doc_payload(entry: dict) -> str:
    return json.dumps(entry, ensure_ascii=False, sort_keys=True)


def email_payload(subject: str, body: str, to: str) -> str:
    return json.dumps({"subject": subject, "body": body, "to": to}, sort_keys=True)


async def _call(entry: dict, subject: str, body: str, to: str, tokens: dict | None):
    params = StdioServerParameters(command=sys.executable, args=["-m", "mcp_server.server"], cwd=str(ROOT))
    async with stdio_client(params) as (r, w):
        async with ClientSession(r, w) as s:
            await s.initialize()
            tools = [t.name for t in (await s.list_tools()).tools]
            out = {"tools_discovered": tools}
            dp, ep = doc_payload(entry), email_payload(subject, body, to)
            t = tokens or {}
            for name, args in [
                ("append_to_doc", {"entry_json": dp, "approval_token": t.get("doc", "")}),
                ("create_email_draft", {"subject": subject, "body": body, "to": to, "approval_token": t.get("email", "")}),
            ]:
                res = await s.call_tool(name, args)
                text = " ".join(c.text for c in res.content if hasattr(c, "text"))
                out[name] = {"ok": not res.isError, "result": text}
            return out


def run_approved_actions(entry, subject, body, to="product-team@example.com"):
    """Call after a human approved. Mints HMAC approval tokens for the exact payloads shown."""
    tokens = {"doc": sign(doc_payload(entry)), "email": sign(email_payload(subject, body, to))}
    return asyncio.run(_call(entry, subject, body, to, tokens))


def run_without_approval(entry, subject, body, to="product-team@example.com"):
    """Demo/test helper: proves the server rejects unapproved calls."""
    return asyncio.run(_call(entry, subject, body, to, None))
