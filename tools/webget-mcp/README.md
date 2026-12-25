# webget-mcp — `web_get` + `web_search` MCP tools (prototype)

Daniel, 2026-12-11 ~17:1x: *"we really need two mcp methods, (1) web search
and (2) web get."* ~17:2x: *"For these, they will have maximum sizes. They
aren't for downloading."* / *"Good observation with tailnet yes. That needs
to be a specific token grant."*

This package is the prototype: a standalone **MCP server** exposing two
tools, wired so vLLM's existing `MCPToolServer` (an MCP *client*) can attach
to it.

```
tools/webget-mcp/
  webget_core.py      # security gate + hard-cap fetch — pure stdlib, tested
  server.py           # thin MCP adapter (needs `pip install mcp`)
  test_webget_core.py # 23 offline tests (unit, no network)
  README.md
```

## The security model (the part that matters)

| Rule (Daniel) | Implementation |
|---|---|
| **Hard max size — "not for downloading"** | `max_bytes` on decoded text; **default 1 MiB, hard ceiling 8 MiB** (`MAX_MAX_BYTES`). Enforced two ways: (1) a **Content-Length** > 4×cap is refused *up front* (an 80 MB page is never streamed to cut to 1 MB); (2) the stream is read in ≤64 KiB chunks and cut at 4×cap wire bytes, then the decoded text is cut to `max_bytes`. Binary `Content-Type`s (the rest beyond text/json/xml/js/markdown) are refused — web_get is read-only for text. |
| **Private ranges blocked** | `check_url` refuses loopback, RFC1918 (10/8, 172.16/12, 192.168/16), link-local (169.254/16 — kills the cloud-metadata attack), CGNAT, ULA (fc00::/7), multicast, reserved, unspecified. For hostnames it **resolves via `getaddrinfo` and gates every returned address**; a DNS failure is a refusal, not a pass, and one private address among several refuses the whole host. |
| **Tailnet only with an explicit token grant** | 100.64.0.0/10 (RFC 6598, Tailspace) is private-blocked *by default*. A grant function `tailnet_grant(host) -> bool` is the **only** path through. Grants are **per-hostname, never wildcard**, and a **literal tailnet IP is never grantable** (grants are named entries in the roles table — you can't grant a raw IP). |

### Tailnet grant — prototype vs production
- **Prototype (ships here):** `server.py`'s `_tailnet_grant_for` reads an
  explicit named env list `TETNIC_WEB_GET_TAILNET_HOSTS="a.ts, b.ts"` so a
  developer can exercise the path without a live roles table.
- **Production:** this lookup **must consult the member's roles store**
  ("a specific token grant … a new capability in the roles table") and **must
  not read env**. The env path is a stand-in and is flagged as such in the
  docstring. The `web_get_core.check_url` contract (grants are a closure over
  the hostname, no wildcards, no IP literals) is already production-shaped.

## Run

```bash
pip install mcp                       # SDK; the core itself is stdlib-only
python tools/webget-mcp/server.py --transport stdio
# env:
#   TETNIC_WEB_GET_MAX_BYTES=1048576      # optional cap override (<= 8 MiB)
#   TETNIC_WEB_GET_TAILNET_HOSTS=a.ts     # prototype tailnet grant list
#   TETNIC_WEB_SEARCH_URL=https://…/       # web_search JSON backend (optional)
```

## Wire into vLLM

vLLM's `MCPToolServer` (`vllm/entrypoints/mcp/tool_server.py`) is an MCP
**client**; it takes a `--model`/tool-server URL and lists+invokes remote
tools. Point it at this server (stdio in-process, or SSE/streamable-http on a
port) and `web_get`/`web_search` appear as ordinary tools to the model. The
`web_search` backend is deliberately a pluggable JSON endpoint
(`TETNIC_WEB_SEARCH_URL`) so the lab can aim it at SearXNG or any engine
without touching this package.

## Tests

```bash
cd tools/webget-mcp && python3 -m unittest test_webget_core -v   # 23 tests, offline
```

No network is touched: `getaddrinfo` is stubbed where the gate resolves
hostnames, and `urlopen` is stubbed where the fetch path runs (loopback is
refused by design, so a real fetch could never target 127.0.0.1 anyway).
Coverage: scheme/empty/no-host refusal, every private/literal-IP class,
DNS-failure refusal, tailnet grant allow/deny + host-scoping, mixed-address
refusal, hard-cap truncation + flag, up-front oversized refusal, binary-content
refusal, charset handling, HTTP-error surfacing, env cap knob, grant list.

## NOT done (prototype boundaries)
- `web_search` has no built-in engine — it's a thin JSON-backend adapter;
  Daniel named the *method*, the backend is the lab's to point it at.
- Tailnet grant is env-list in the prototype; the roles-table lookup is the
  production contract (documented above).
- No response caching, no per-request metering hook (AGENTS.md: agent access
  keys gate & meter silently at the member surface — that lives outside this
  tool).
- Not yet exercised end-to-end through a live MCP client against a real page.
