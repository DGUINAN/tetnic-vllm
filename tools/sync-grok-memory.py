#!/usr/bin/env python3
"""Copy xeon-ai-1 Grok workspace intel into memory/grok/ for git.

Graft/tetnic-era sessions (mtime on/after 2026-09-17): chat_history.jsonl
+ compaction markdown only. Does not copy 1Cat production debug
sessions or session_resume leave-notes. Redacts ghp_ / github_pat_.
"""
from __future__ import annotations

import datetime
import glob
import os
import re
import shutil
import sys

GRAFT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DEST = os.path.join(GRAFT, "memory", "grok")
SESS_ROOT = os.path.expanduser("~/.grok/sessions/%2Fhome%2Fcrypt")
WS = os.path.expanduser("~/.grok/memory-v2/workspaces/crypt-3fdd5ac2")
CUTOFF = datetime.datetime(2026, 9, 17).timestamp()
TOKEN_RE = re.compile(r"ghp_[A-Za-z0-9]{10,}|github_pat_[A-Za-z0-9_]{10,}")


def redact(text: str) -> str:
    return TOKEN_RE.sub("ghp_[REDACTED]", text)


def copy_redacted(src: str, dst: str) -> bool:
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    data = open(src, "rb").read()
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        return False
    with open(dst, "w", encoding="utf-8") as f:
        f.write(redact(text))
    shutil.copystat(src, dst, follow_symlinks=True)
    return True


def main() -> int:
    keep_readme = os.path.join(DEST, "README.md")
    readme = open(keep_readme).read() if os.path.isfile(keep_readme) else None
    if os.path.isdir(DEST):
        shutil.rmtree(DEST)
    os.makedirs(DEST)
    if readme:
        open(os.path.join(DEST, "README.md"), "w").write(readme)

    # Inbox only. Skip Grok "dream" archive and 1Cat production debug.
    src = os.path.join(WS, "observations", "_inbox")
    if os.path.isdir(src):
        skip = ("01a0afdf-8c3b-7831-9a86-82184c447afc",)
        for fn in os.listdir(src):
            if not fn.endswith(".md"):
                continue
            if any(s in fn for s in skip):
                continue
            copy_redacted(
                os.path.join(src, fn),
                os.path.join(DEST, "workspace", "observations", "_inbox", fn),
            )

    # Do not copy 1Cat production debug session_resume notes.

    index_rows = []
    if os.path.isdir(SESS_ROOT):
        for d in sorted(os.listdir(SESS_ROOT)):
            p = os.path.join(SESS_ROOT, d)
            if not os.path.isdir(p) or not d.startswith("01a"):
                continue
            if os.stat(p).st_mtime < CUTOFF:
                continue
            out = os.path.join(DEST, "sessions", d)
            os.makedirs(out, exist_ok=True)
            ch = os.path.join(p, "chat_history.jsonl")
            if os.path.isfile(ch):
                copy_redacted(ch, os.path.join(out, "chat_history.jsonl"))
            comp = os.path.join(p, "compaction")
            if os.path.isdir(comp):
                for fn in os.listdir(comp):
                    if fn.endswith(".md"):
                        copy_redacted(
                            os.path.join(comp, fn),
                            os.path.join(out, "compaction", fn),
                        )
            mtime = datetime.datetime.fromtimestamp(
                os.stat(p).st_mtime
            ).isoformat(timespec="minutes")
            ch_kb = os.path.getsize(ch) // 1024 if os.path.isfile(ch) else 0
            nseg = len(glob.glob(os.path.join(out, "compaction", "segment_*.md")))
            index_rows.append((mtime, d, ch_kb, nseg))

    os.makedirs(os.path.join(DEST, "sessions"), exist_ok=True)
    with open(os.path.join(DEST, "sessions", "INDEX.md"), "w") as f:
        f.write("# Graft-era Grok sessions (from 2026-09-17)\n\n")
        f.write("Live path: `~/.grok/sessions/%2Fhome%2Fcrypt/<id>/`.\n")
        f.write("Git copy keeps `chat_history.jsonl` and `compaction/*.md` only.\n\n")
        f.write("| Ended | Session | chat_history KiB | compaction segs |\n")
        f.write("|---|---|---:|---:|\n")
        for mtime, d, ch_kb, nseg in index_rows:
            f.write(f"| {mtime} | `{d}` | {ch_kb} | {nseg} |\n")
        f.write(f"\n{len(index_rows)} sessions.\n")

    print(f"wrote {DEST} ({len(index_rows)} sessions)", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
