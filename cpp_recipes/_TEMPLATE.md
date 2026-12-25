# Recipe: `vllm/path/to/file.py`

| | |
|---|---|
| **Status** | `packed` / `already-C++` / `planned` / `python-stays` |
| **Gift** | 1Cat / vLLM / both |
| **Python** | graft or 1Cat path (keep on disk as the `From:` target) |
| **C++** | path + op name. File header: `// From: <python path>  <function>` |
| **Oracle** | Python function still used in tests |
| **Kill switch** | env var, default on |
| **Build** | script / target. Lab venv only. |
| **Tests** | command, leftover VRAM or CPU |

## Intent

One sentence the `.so` must make unskippable.

## When main updates this Python

- Stay Python if …
- Extend this C++ if …
- New family if …

## Invariants

- page length …
- dest / slot / padding …

## Complexities / traps

-

## Main pulls

| When | main SHA | Delta | Decision |
|---|---|---|---|
| | | | |

## Do not

-
