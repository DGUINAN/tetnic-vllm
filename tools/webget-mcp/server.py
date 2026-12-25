# SPDX-License-Identifier: Apache-2.0
"""webget-mcp: standalone MCP server exposing web_get + web_search (prototype).

Daniel (2026-12-11 ~17:1x): "we really need two mcp methods, (1) web search
and (2) web get" — "maximum sizes. They aren't for downloading", "private
ranges blocked", "tailnet reachable ONLY with a specific token grant".

Run:  pip install mcp
      python tools/webget-mcp/server.py --transport stdio
wire:  vLLM's MCPToolServer takes this URL/config as an MCP client
       (tools/ entrypoint flag).

The security+fentch core lives in webget_core.py (pure stdlib, fully unit
tested; this file is a thin adapter that needs the `mcp` SDK at runtime).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any, Optional

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from webget_core import (  # noqa: E402
    DEFAULT_MAX_BYTES,
    MAX_MAX_BYTES,
    WebGetError,
    check_url,
    web_get,
)

def _max_bytes_from_env() -> int:
    raw = os.environ.get("TETNIC_WEB_GET_MAX_BYTES", "")
    if raw:
        try:
            v = int(raw)
        except ValueError:
            raise SystemExit(f"TETNIC_WEB_GET_MAX_BYTES must be an int, got {raw!r}")
        if not (0 < v <= MAX_MAX_BYTES):
            raise SystemExit(
                f"TETNIC_WEB_GET_MAX_BYTES must be in (0, {MAX_MAX_BYTES}]"
            )
        return v
    return DEFAULT_MAX_BYTES


def _tailnet_grant_for(host: str) -> bool:
    """Placeholder grant lookup.

    REAL wiring (per Daniel): a grant is a row in the roles table on the
    member — "specific token grant". In the prototype: explicit env opt-in
    with a named list of tailnet hostnames (no wildcards), so a developer
    can exercise the path without a live roles table. In production this
    function must consult the member's roles store and MUST NOT read env.
    """
    allowed = os.environ.get("TETNIC_WEB_GET_TAILNET_HOSTS", "").split(",")
    return host in {h.strip() for h in allowed if h.strip()}


def web_get_tool(
    url: str,
    max_bytes: Optional[int] = None,
) -> dict[str, Any]:
    """MCP tool body for web_get. Returns a plain dict (MCP text content)."""
    cap = max_bytes if max_bytes is not None else _max_bytes_from_env()
    try:
        res = web_get(
            url,
            max_bytes=cap,
            tailnet_grant=_tailnet_grant_for,
        )
    except WebGetError as e:
        return {"ok": False, "error": str(e)}
    return {
        "ok": True,
        "url": res.url,
        "final_url": res.final_url,
        "status": res.status,
        "content_type": res.content_type,
        "total_bytes": res.total_bytes,
        "truncated": res.truncated,
        "body": res.body,
    }


def web_search_tool(query: str, max_results: int = 5) -> dict[str, Any]:
    """MCP tool body for web_search (prototype).

    The prototype wire is a JSON provider endpoint (TETNIC_WEB_SEARCH_URL)
    rather than a hard-coded engine, so the lab can point it at any
    search backend (SearXNG included). If unset, the tool refuses with a
    clear message instead of silently answering.
    """
    import urllib.request

    endpoint = os.environ.get("TETNIC_WEB_SEARCH_URL", "")
    if not endpoint:
        return {
            "ok": False,
            "error": (
                "web_search not configured: set TETNIC_WEB_SEARCH_URL to a "
                "JSON search endpoint (prototype wire)"
            ),
        }
    if not (1 <= max_results <= 20):
        return {"ok": False, "error": "max_results must be 1..20"}

    req = urllib.request.Request(
        endpoint,
        data=json.dumps({"q": query, "n": max_results}).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
        timeout=15.0,
    )
    try:
        with urllib.request.urlopen(req) as resp:
            payload = json.loads(resp.read(1 << 20))
    except Exception as e:
        return {"ok": False, "error": f"search backend failed: {e}"}
    results = payload.get("results", [])[:max_results]
    return {"ok": True, "query": query, "results": results}


def _build_server():
    from mcp.server.fastmcp import FastMCP

    mcp = FastMCP("tetnic-webget")

    @mcp.tool()
    def web_get(url: str, max_bytes: Optional[int] = None) -> dict:
        """Fetch a URL and return its TEXT content, hard-capped (max default
        1 MiB, ceiling 8 MiB). Not for downloading. Loopback / private /
        link-local / reserved ranges are refused; 100.64.0.0/10 (tailnet)
        only with an explicit role grant on that hostname."""
        return web_get_tool(url, max_bytes=max_bytes)

    @mcp.tool()
    def web_search(query: str, max_results: int = 5) -> dict:
        """Web search (prototype wire: TETNIC_WEB_SEARCH_URL JSON endpoint).
        Returns up to max_results (1..20) {title,url,snippet} rows."""
        return web_search_tool(query, max_results=max_results)

    return mcp


def main() -> None:
    ap = argparse.ArgumentParser(description="tetnic web_get/web_search MCP server")
    ap.add_argument(
        "--transport",
        choices=["stdio", "sse", "streamable-http"],
        default="stdio",
    )
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8321)
    args = ap.parse_args()

    mcp = _build_server()
    mcp.run(transport=args.transport)


if __name__ == "__main__":
    main()
