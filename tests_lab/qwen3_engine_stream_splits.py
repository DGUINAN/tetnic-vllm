#!/usr/bin/env python3
# tetnic 11-05: 1Cat #1313 intent check on the new upstream qwen3_coder engine parser (real Qwen3.8 tokenizer, every delta size
# 1..64 + 300 random splits). Usage: python tests_lab/qwen3_engine_stream_splits.py <repo> <model dir with tokenizer.json>
import sys, json, itertools
sys.path.insert(0, sys.argv[1])
from unittest.mock import MagicMock
from transformers import AutoTokenizer
from vllm.tool_parsers import ToolParserManager
tok = AutoTokenizer.from_pretrained(sys.argv[2])
P = ToolParserManager.get_tool_parser("qwen3_coder")
text = ("Let me read it.\n\n<tool_call>\n<function=read_file>\n<parameter=path>\n/tmp/a b.txt\n</parameter>\n"
        "<parameter=n>\n3\n</parameter>\n</function>\n</tool_call>")
ids = tok.encode(text, add_special_tokens=False)
req = MagicMock(); req.tools = None; req.tool_choice = "auto"
bad = 0; tried = 0
def run(sizes):
    p = P(tok)
    prev_t, prev_ids, i, out = "", [], 0, []
    for k in sizes:
        d_ids = ids[i:i + k]; i += k
        if not d_ids: break
        cur_ids = prev_ids + d_ids; cur_t = tok.decode(cur_ids)
        d = p.extract_tool_calls_streaming(prev_t, cur_t, cur_t[len(prev_t):], tuple(prev_ids), tuple(cur_ids), tuple(d_ids), req)
        out.append(d); prev_t, prev_ids = cur_t, cur_ids
    name = next((tc.function.name for d in out if d and d.tool_calls for tc in d.tool_calls if tc.function and tc.function.name), None)
    args = "".join(tc.function.arguments for d in out if d and d.tool_calls for tc in d.tool_calls if tc.function and tc.function.arguments)
    content = "".join(d.content for d in out if d and d.content)
    return name, args, content
for k in (1, 2, 3, 4, 5, 6, 8, 16, 64):
    tried += 1
    name, args, content = run([k] * len(ids))
    ok = name == "read_file" and json.loads(args or "{}").get("path") == "/tmp/a b.txt"
    bad += not ok
    print(f"k={k}: {'OK ' if ok else 'BAD'} name={name} args={args!r} content={content!r}")
# every split point of the call region into 2-4 deltas
import random; random.seed(0)
for _ in range(300):
    cuts = sorted(random.sample(range(1, len(ids)), random.randint(1, 5)))
    sizes = [b - a for a, b in zip([0] + cuts, cuts + [len(ids)])]
    name, args, content = run(sizes); tried += 1
    if not (name == "read_file" and args and json.loads(args).get("path") == "/tmp/a b.txt"):
        bad += 1
        if bad < 6: print("BAD sizes", sizes, name, repr(args), repr(content))
print(f"TOTAL bad {bad} of {tried}; ids {len(ids)}")
