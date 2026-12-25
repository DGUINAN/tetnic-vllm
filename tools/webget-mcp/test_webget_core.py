# SPDX-License-Identifier: Apache-2.0
"""Offline tests for webget_core: the security gate + hard-size cap.

Run:  python3 -m unittest tools/webget-mcp/test_webget_core.py  (from repo root)
      or:  python3 -m unittest test_webget_core  (from this dir)

No network is touched: DNS is stubbed where the gate resolves hostnames, and
urlopen is stubbed where the fetch path is exercised (loopback is refused by
design, so a real fetch test could never run against 127.0.0.1 anyway).
"""

from __future__ import annotations

import io
import os
import socket
import sys
import unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import webget_core as wc  # noqa: E402


def _gai(host, ip):
    """Build a getaddrinfo-style record for one literal IP."""
    return [
        (socket.AF_INET, socket.SOCK_STREAM, 6, "", (ip, 443)),
    ]


class TestCheckUrlGate(unittest.TestCase):
    """check_url: scheme, private ranges, tailnet grant, DNS refusal."""

    def test_scheme_refused(self):
        for url in (
            "ftp://example.com/x",
            "file:///etc/passwd",
            "gopher://example.com",
        ):
            with self.assertRaises(wc.WebGetError):
                wc.check_url(url)

    def test_empty_url_refused(self):
        with self.assertRaises(wc.WebGetError):
            wc.check_url("")

    def test_no_host_refused(self):
        with self.assertRaises(wc.WebGetError):
            wc.check_url("http:///path-only")

    def test_literal_private_ips_refused(self):
        for host in (
            "127.0.0.1",        # loopback
            "10.0.0.5",         # RFC1918
            "192.168.1.1",      # RFC1918
            "172.16.0.9",       # RFC1918
            "169.254.169.254",  # link-local (cloud metadata!)
            "100.64.0.9",   # tailnet literal (gitea) — grant is per-hostname
            "198.18.0.1",       # benchmarking
            "0.0.0.0",
            "255.255.255.255",
        ):
                with self.assertRaises(wc.WebGetError, msg=host):
                    wc.check_url(f"https://{host}/")

    def test_literal_reserved_and_ula_refused(self):
        for host in ("fc00::1", "fe80::1", "2001:db8::1", "192.0.2.1"):
            with self.assertRaises(wc.WebGetError, msg=host):
                wc.check_url(f"https://{host}/")

    def test_public_ip_literal_allowed(self):
        self.assertEqual(wc.check_url("https://93.184.216.34/"), "93.184.216.34")

    def test_host_resolving_to_private_refused(self):
        with mock.patch.object(socket, "getaddrinfo", return_value=_gai("x", "10.1.2.3")):
            with self.assertRaises(wc.WebGetError):
                wc.check_url("https://evil.example/")

    def test_dns_failure_is_refusal(self):
        with mock.patch.object(
            socket, "getaddrinfo", side_effect=socket.gaierror("nope")
        ):
            with self.assertRaises(wc.WebGetError):
                wc.check_url("https://nope.example/")

    def test_tailnet_host_without_grant_refused(self):
        with mock.patch.object(
            socket, "getaddrinfo", return_value=_gai("x", "100.64.0.9")
        ):
            with self.assertRaises(wc.WebGetError):
                wc.check_url("https://claw-ts/")

    def test_tailnet_host_with_grant_allowed(self):
        with mock.patch.object(
            socket, "getaddrinfo", return_value=_gai("x", "100.64.0.9")
        ):
            self.assertEqual(
                wc.check_url("https://claw-ts/", tailnet_grant=lambda h: h == "claw-ts"),
                "claw-ts",
            )

    def test_grant_is_host_scoped_not_wildcard(self):
        # A grant for one host must not cover another host in the same space.
        with mock.patch.object(
            socket, "getaddrinfo", return_value=_gai("x", "100.64.0.42")
        ):
            with self.assertRaises(wc.WebGetError):
                wc.check_url(
                    "https://other-ts/", tailnet_grant=lambda h: h == "claw-ts"
                )

    def test_public_host_allowed(self):
        with mock.patch.object(
            socket, "getaddrinfo", return_value=_gai("x", "93.184.216.34")
        ):
            self.assertEqual(wc.check_url("https://example.com/"), "example.com")

    def test_host_resolving_mixed_one_private_refuses(self):
        infos = _gai("x", "93.184.216.34") + _gai("x", "10.9.8.7")
        with mock.patch.object(socket, "getaddrinfo", return_value=infos):
            with self.assertRaises(wc.WebGetError):
                wc.check_url("https://split.example/")


class _FakeResp:
    def __init__(self, body: bytes, content_type: str = "text/html",
                 status: int = 200, content_length=None,
                 final_url: str = "https://example.com/final"):
        self._body = io.BytesIO(body)
        self.headers = {
            "Content-Type": content_type,
            **({"Content-Length": str(len(body))} if content_length is None
               else {"Content-Length": content_length}),
        }
        self.status = status
        self._final = final_url

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self._body.close()
        return False

    def geturl(self):
        return self._final

    def read(self, n=-1):
        return self._body.read(n)


def _patch_urlopen(fake: _FakeResp):
    return mock.patch.object(wc.urllib.request, "urlopen", return_value=fake)


class TestWebGetCap(unittest.TestCase):
    """web_get: hard size cap, truncation, content-type + decode behaviour.

    These use a stubbed urlopen against a public literal IP host (the gate
    passes 93.184.216.34 directly, no DNS).
    """

    HOST = "https://93.184.216.34/page"

    def fetch(self, body, content_type="text/html", **kw):
        fake = _FakeResp(body, content_type=content_type)
        with _patch_urlopen(fake):
            return wc.web_get(self.HOST, **kw)

    def test_small_body_full(self):
        r = self.fetch(b"hello world", max_bytes=1 << 20)
        self.assertEqual(r.body, "hello world")
        self.assertFalse(r.truncated)
        self.assertEqual(r.status, 200)

    def test_cap_truncates_and_flags(self):
        # body 8000 B (= 4x cap 2000) passes the upfront guard, then the
        # decode cap cuts to 2000.
        r = self.fetch(b"x" * 8000, max_bytes=2000)
        self.assertEqual(len(r.body), 2000)
        self.assertTrue(r.truncated)
        self.assertGreaterEqual(r.total_bytes, 8000)

    def test_declared_oversized_refused_upfront(self):
        # Server declares 10 MB; cap 1 MiB -> refused before streaming.
        fake = _FakeResp(b"", content_length=10 * (1 << 20))
        with _patch_urlopen(fake):
            with self.assertRaises(wc.WebGetError):
                wc.web_get(self.HOST, max_bytes=1 << 20)

    def test_max_bytes_validation(self):
        with self.assertRaises(wc.WebGetError):
            wc.web_get(self.HOST, max_bytes=0)
        with self.assertRaises(wc.WebGetError):
            wc.web_get(self.HOST, max_bytes=wc.MAX_MAX_BYTES + 1)

    def test_binary_content_type_refused(self):
        fake = _FakeResp(b"%PDF-1.4 fake", content_type="application/pdf")
        with _patch_urlopen(fake):
            with self.assertRaises(wc.WebGetError):
                wc.web_get(self.HOST, max_bytes=1 << 20)

    def test_json_content_type_allowed(self):
        r = self.fetch(b'{"a":1}', content_type="application/json")
        self.assertEqual(r.body, '{"a":1}')

    def test_charset_from_content_type(self):
        fake = _FakeResp("héllo".encode("iso-8859-1"),
                         content_type="text/html; charset=iso-8859-1")
        with _patch_urlopen(fake):
            r = wc.web_get(self.HOST, max_bytes=1 << 20)
        self.assertEqual(r.body, "héllo")
        self.assertEqual(r.encoding, "iso-8859-1")

    def test_http_error_surfaced(self):
        import urllib.error

        def raise_404(*a, **k):
            raise urllib.error.HTTPError(
                self.HOST, 404, "Not Found", None, None
            )

        with mock.patch.object(wc.urllib.request, "urlopen", side_effect=raise_404):
            with self.assertRaisesRegex(wc.WebGetError, "HTTP 404"):
                wc.web_get(self.HOST)


class TestServerAdapter(unittest.TestCase):
    """server.py glue: env cap knob + tailnet grant list (no mcp import)."""

    def _load(self):
        import importlib

        import server

        importlib.reload(server)
        return server

    def test_env_cap_validation(self):
        server = self._load()
        with mock.patch.dict(os.environ, {"TETNIC_WEB_GET_MAX_BYTES": "4194304"}):
            self.assertEqual(server._max_bytes_from_env(), 4194304)
        with mock.patch.dict(os.environ, {"TETNIC_WEB_GET_MAX_BYTES": "0"}, clear=False):
            with self.assertRaises(SystemExit):
                server._max_bytes_from_env()

    def test_tailnet_grant_env_list(self):
        server = self._load()
        with mock.patch.dict(
            os.environ, {"TETNIC_WEB_GET_TAILNET_HOSTS": "a.ts, b.ts"}
        ):
            self.assertTrue(server._tailnet_grant_for("a.ts"))
            self.assertTrue(server._tailnet_grant_for("b.ts"))
            self.assertFalse(server._tailnet_grant_for("c.ts"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
