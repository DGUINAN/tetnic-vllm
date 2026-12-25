# SPDX-License-Identifier: Apache-2.0
"""webget-mcp core: safe URL fetch for the tetnic MCP web_get/web_search tools.

Design (Daniel, 2026-12-11 ~17:2x):
  * "For these, they will have maximum sizes. They aren't for downloading."
    -> HARD byte cap on response body, enforced while reading (never download).
  * "Private ranges blocked"
    -> loopback / RFC1918 / link-local / CGNAT / ULA / reserved / multicast:
       refused.
  * "tailnet reachable ONLY with an explicit token grant (new capability in
    the roles table)"
    -> 100.64.0.0/10 (RFC 6598, Tailscale's space) is private-blocked by
       default; a caller-supplied role grant (roles table lookup) is the ONLY
       way to reach it. No bypass by URL string, header, or env var.

The core is pure stdlib on purpose: it must be testable and auditable without
the `mcp` SDK (see server.py for the thin MCP wrapper, README for wiring).
"""

from __future__ import annotations

import ipaddress
import socket
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Callable, Optional
from urllib.parse import urlsplit

__all__ = [
    "WebGetError",
    "FetchResult",
    "TailnetGrant",
    "check_url",
    "web_get",
    "DEFAULT_MAX_BYTES",
    "MAX_MAX_BYTES",
    "DEFAULT_TIMEOUT_S",
]

# ---------------------------------------------------------------------------
# limits
# ---------------------------------------------------------------------------

#: Default hard cap on returned body bytes. 1 MB of text is ~250k tokens;
#: "not for downloading" (Daniel).
DEFAULT_MAX_BYTES = 1 << 20  # 1 MiB

#: The tool must never be configured above 8 MiB; hard ceiling on the knob.
MAX_MAX_BYTES = 8 << 20

DEFAULT_TIMEOUT_S = 15.0

_ALLOWED_SCHEMES = ("http", "https")

# 100.64.0.0/10 — RFC 6598 "Shared Address Space"; Tailscale CGNAT range.
_TAILNET_NET = ipaddress.ip_network("100.64.0.0/10")


class WebGetError(Exception):
    """Raised for any refused / failed web_get. Message is safe to show a user."""


@dataclass(frozen=True)
class FetchResult:
    url: str                 # original requested URL
    final_url: str           # after redirects
    status: int
    content_type: str
    total_bytes: int         # bytes available at fetch time (>= len(body) if truncated)
    body: str                # decoded text, capped at max_bytes of *decoded* size
    truncated: bool          # True when the cap cut the body
    encoding: str = field(default="utf-8")


# ---------------------------------------------------------------------------
# private-range gating
# ---------------------------------------------------------------------------

def _is_private_ip(ip: ipaddress._BaseAddress) -> bool:
    return (
        ip.is_private
        or ip.is_loopback
        or ip.is_link_local
        or ip.is_multicast
        or ip.is_reserved
        or ip.is_unspecified
    )


def _is_tailnet_ip(ip: ipaddress._BaseAddress) -> bool:
    return ip in _TAILNET_NET


def check_url(
    url: str,
    tailnet_grant: Optional[Callable[[str], bool]] = None,
) -> str:
    """Validate + gate one URL string.

    Returns the hostname (for logging).
    Raises WebGetError with a user-safe message for every refusal class:
      - scheme not http/https
      - missing host
      - host that is a literal private IP (always refused; tailnet grant does
        NOT apply to literal-IP hosts — grants are per-hostname, see README)
      - host that resolves to a private address (DNS checked)
      - tailnet (100.64.0.0/10) target without tailnet_grant(host) == True
    """
    if not url or not isinstance(url, str):
        raise WebGetError("url must be a non-empty string")

    parts = urlsplit(url)
    if parts.scheme not in _ALLOWED_SCHEMES:
        raise WebGetError(
            f"scheme {parts.scheme!r} not allowed (http/https only)"
        )
    host = parts.hostname
    if not host:
        raise WebGetError("url has no host")

    # Reject non-default ports 0/65536; keep the parsed port for the gate.
    try:
        port = parts.port  # may be None
    except ValueError as e:
        raise WebGetError(f"bad port in url: {e}") from None

    # 1) Literal IP host: decide directly, no DNS.
    try:
        literal_ip = ipaddress.ip_address(host)
    except ValueError:
        literal_ip = None

    if literal_ip is not None:
        if _is_tailnet_ip(literal_ip):
            # Tailspace by literal IP is never grantable: grants are named.
            raise WebGetError(
                "tailnet IP literals are not reachable; grant is per-hostname "
                "in the roles table"
            )
        if _is_private_ip(literal_ip):
            raise WebGetError("private IP range is not reachable")
        return host

    # 2) Hostname: resolve (getaddrinfo) and gate every address.
    #    DNS failure is a refusal, not a pass.
    try:
        infos = socket.getaddrinfo(host, port or (443 if parts.scheme == "https" else 80),
                                   proto=socket.IPPROTO_TCP)
    except socket.gaierror as e:
        raise WebGetError(f"dns failure for host {host!r}: {e}") from None
    if not infos:
        raise WebGetError(f"dns returned no addresses for {host!r}")

    grant = (
        tailnet_grant(host) is True
        if tailnet_grant is not None
        else False
    )
    for family, _type, _proto, _canon, sockaddr in infos:
        ip = ipaddress.ip_address(sockaddr[0])
        if _is_tailnet_ip(ip):
            if not grant:
                raise WebGetError(
                    "tailnet host requires an explicit role grant "
                    "(roles table); refused"
                )
            continue  # granted tailnet: allow
        if _is_private_ip(ip):
            raise WebGetError("private IP range is not reachable")
    return host


# ---------------------------------------------------------------------------
# fetch (hard cap enforced while streaming)
# ---------------------------------------------------------------------------

def web_get(
    url: str,
    *,
    max_bytes: int = DEFAULT_MAX_BYTES,
    timeout_s: float = DEFAULT_TIMEOUT_S,
    tailnet_grant: Optional[Callable[[str], bool]] = None,
    user_agent: str = "tetnic-webget/0.1",
) -> FetchResult:
    """Fetch a URL and return decoded text, hard-capped at max_bytes.

    The cap is enforced on the *decoded* body: we read up to
    max_bytes * 4 wire bytes (base64-ish slack for UTF-8 worst case is 3;
    keep 4) then cut, so a hostile 10 GB page cannot be buffered.
    """
    if not (0 < max_bytes <= MAX_MAX_BYTES):
        raise WebGetError(
            f"max_bytes must be in (0, {MAX_MAX_BYTES}]; got {max_bytes}"
        )
    check_url(url, tailnet_grant=tailnet_grant)

    req = urllib.request.Request(
        url,
        headers={"User-Agent": user_agent, "Accept": "text/html,*/*"},
        method="GET",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            final_url = resp.geturl()
            status = resp.status
            ctype = resp.headers.get("Content-Type", "")
            declared = resp.headers.get("Content-Length")
            try:
                declared_n = int(declared) if declared is not None else None
            except ValueError:
                declared_n = None

            # Refuse >4x cap up-front when the server declares it: no point
            # streaming an 80 MB page to cut to 1 MB. (Chunked/no-length
            # pages stream and cut mid-read.)
            if declared_n is not None and declared_n > max_bytes * 4:
                raise WebGetError(
                    f"declared body {declared_n} B exceeds "
                    f"{max_bytes * 4} B (4x cap); not for downloading"
                )

            wire_cap = max_bytes * 4
            chunks: list[bytes] = []
            wire_total = 0
            while wire_total < wire_cap:
                chunk = resp.read(min(65536, wire_cap - wire_total))
                if not chunk:
                    break
                chunks.append(chunk)
                wire_total += len(chunk)
            wire_truncated = (wire_total == wire_cap)

            raw = b"".join(chunks)
            total_bytes = declared_n if (declared_n is not None and not wire_truncated) else wire_total

            encoding, body, dtrunc = _decode_capped(
                raw,
                ctype,
                max_bytes,
            )
    except urllib.error.HTTPError as e:
        # 4xx/5xx: surfize status, do not swallow.
        raise WebGetError(f"HTTP {e.code} {e.reason}") from None
    except urllib.error.URLError as e:
        raise WebGetError(f"fetch failed: {e.reason}") from None

    return FetchResult(
        url=url,
        final_url=final_url,
        status=status,
        content_type=ctype,
        total_bytes=total_bytes,
        body=body,
        truncated=True if (dtrunc or wire_truncated) else False,
        encoding=encoding,
    )


def _decode_capped(
    raw: bytes,
    content_type: str,
    max_bytes: int,
) -> tuple[str, str, bool]:
    """Decode capped raw bytes to text; cut to max_bytes decoded chars.

    Returns (encoding_used, text, truncated).
    Only text-ish content is returned; binary content types are refused
    ("not for downloading").
    """
    ct = (content_type or "").lower()
    if ct and not (
        ct.startswith("text/")
        or ct in ("application/json", "application/xml", "application/xhtml+xml")
        or "/json" in ct
        or "/xml" in ct
        or "/javascript" in ct
        or "markdown" in ct
        or "plaintext" in ct
    ):
        raise WebGetError(
            f"content type {content_type!r} is not text; web_get is read-only "
            f"for text, not for downloading"
        )

    enc = "utf-8"
    if ct and ";" in ct:
        for part in ct.split(";")[1:]:
            part = part.strip()
            if part.startswith("charset="):
                enc = part[8:].strip().strip("\"'") or "utf-8"
                break

    try:
        text = raw.decode(enc, errors="replace")
    except (LookupError, UnicodeDecodeError):
        text = raw.decode("utf-8", errors="replace")
        enc = "utf-8(replace)"

    if len(text) > max_bytes:
        return enc, text[:max_bytes], True
    return enc, text, False
