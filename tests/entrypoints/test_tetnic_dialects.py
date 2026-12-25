"""The door's translation of a model's own thinking and tool-call form, cut at every place a stream can be cut."""
import json
import random
import re

import pytest

from vllm.entrypoints.tetnic_dialects import GlimmerDialect, MistralDialect

SPECIAL = {"<|start|>": 1, "<|message|>": 2, "<|eom|>": 3, "<|eot|>": 4}


class Tokenizer:
    def convert_tokens_to_ids(self, tokens):
        return [SPECIAL[t] for t in tokens]


def translate(answer: str, pieces: list[str]) -> tuple[str, str]:
    """What tetnic's client makes of the frames: (thinking, answer)."""
    assert "".join(pieces) == answer
    d, thinking, out = GlimmerDialect(Tokenizer()), [False], {True: "", False: ""}
    for i, piece in enumerate(pieces):
        for ids, text in d.feed(piece, [SPECIAL.get(piece, 99)], i == len(pieces) - 1):
            if d.think_start in ids or d.think_end in ids:
                assert text in ("<think>", "</think>")
                thinking[0] = d.think_start in ids
            else:
                out[thinking[0]] += text
    return out[True], out[False]


def cut(answer: str, seed: int) -> list[str]:
    """Special tokens arrive whole, everything else in random pieces."""
    r, pieces = random.Random(seed), []
    for part in re.split(r"(<\|\w+\|>)", answer):
        while part and part not in SPECIAL:
            n = r.randint(1, 6)
            pieces.append(part[:n])
            part = part[n:]
        if part:
            pieces.append(part)
    return pieces + [""]


CALL = ('<atem:function_calls>\n<atem:invoke name="write_file">\n<atem:parameter name="path">/tmp/a</atem:parameter>\n'
        '<atem:parameter name="text">if a < b and b </ c:\n    print("<a>", \'<atom\')\n</atem:parameter>\n</atem:invoke>\n</atem:function_calls>')
WANT = ('<tool_call>\n<function=write_file>\n<parameter=path>\n/tmp/a\n</parameter>\n<parameter=text>\n'
        'if a < b and b </ c:\n    print("<a>", \'<atom\')\n\n</parameter>\n</function>\n</tool_call>')
NEXT = "<|eom|><|start|>assistant"


@pytest.mark.parametrize("seed", range(200))
def test_thinking_comment_and_two_calls(seed):
    answer = (f" to=self<|message|>I think, a < b.\n{NEXT} to=commentary<|message|>One moment.{NEXT} to=write_file<|message|>{CALL}"
              f"{NEXT} to=write_file<|message|>{CALL}<|eot|>")
    thinking, text = translate(answer, cut(answer, seed))
    assert thinking == "I think, a < b.\n"
    assert re.sub(r"\n+(?=<tool_call>)|\n+$", "", text) == "One moment." + WANT + WANT


@pytest.mark.parametrize("seed", range(50))
def test_answer_without_thinking_keeps_its_text(seed):
    answer = ' to=user<|message|>Write <atem:invoke name="x"> or 1 < 2, then <'  # cut off by the token limit
    assert translate(answer, cut(answer, seed)) == ("", answer.split("<|message|>")[1])


def test_thinking_cut_off_is_closed():
    assert translate(" to=self<|message|>I th", [" to=self", "<|message|>", "I th"]) == ("I th", "")


@pytest.mark.parametrize(
    ("asked", "given"),
    [({}, {}), ({"enable_thinking": True}, {}), ({"enable_thinking": False}, {"reasoning_effort": "low"}),
     ({"reasoning_effort": "max"}, {"reasoning_effort": "xhigh"}), ({"reasoning_effort": "none"}, {"reasoning_effort": "low"}),
     ({"reasoning_effort": "odd", "tools": [1]}, {"tools": [1]}), ({"reasoning_effort": "high"}, {"reasoning_effort": "high"})],
)
def test_template_settings(asked, given):
    assert GlimmerDialect.template_kwargs(dict(asked)) == given


def test_tool_results_keep_their_name_when_ids_repeat():
    def call(name):
        return {"role": "assistant", "content": "", "tool_calls": [{"id": "call_1", "function": {"name": name}}]}

    result = {"role": "tool", "content": "done", "tool_call_id": "call_1"}
    first = [call("edit"), result]
    longer = first + [call("read"), result, {**result, "name": "given"}, {"role": "tool", "content": "lost"}]
    named = GlimmerDialect.messages(longer)
    assert [m["name"] for m in named if m["role"] == "tool"] == ["edit", "read", "given", "tool"]
    assert named[:2] == GlimmerDialect.messages(first)
    assert "name" not in result


MISTRAL = {"[THINK]": 34, "[/THINK]": 35, "[TOOL_CALLS]": 9, "[ARGS]": 32}


class MistralTokenizer:
    def convert_tokens_to_ids(self, tokens):
        return [MISTRAL[t] for t in tokens]


def mistral(answer: str, seed: int) -> tuple[str, str, int]:
    """Random cuts, and the text of a mark may come after its token id, as from a real detokenizer."""
    r, d, thinking, out, sent = random.Random(seed), MistralDialect(MistralTokenizer()), False, {True: "", False: ""}, 0
    parts = [p for p in re.split(r"(\[/?(?:THINK|TOOL_CALLS|ARGS)\])", answer) if p]
    steps = []
    for part in parts:
        if part in MISTRAL:
            n = r.choice([0, 0, r.randint(1, len(part) - 1)])
            steps += [([MISTRAL[part]], part[:len(part) - n])] + ([([], part[len(part) - n:])] if n else [])
        else:
            while part:
                n = r.randint(1, 9)
                steps.append(([99], part[:n]))
                part = part[n:]
    while len(steps) > 1 and r.random() < 0.5:  # several tokens in one frame, as with drafts
        i = r.randrange(len(steps) - 1)
        steps[i:i + 2] = [(steps[i][0] + steps[i + 1][0], steps[i][1] + steps[i + 1][1])]
    for i, (ids, text) in enumerate([*steps, ([], "")]):
        for own, piece in d.feed(text, ids, i == len(steps)):
            sent += len(own)
            if own in ([34], [35]):
                assert piece == ("<think>" if own == [34] else "</think>")
                thinking = own == [34]
            else:
                assert 34 not in own and 35 not in own
                out[thinking] += piece
    return out[True], out[False], sent


@pytest.mark.parametrize("seed", range(300))
def test_mistral_thinking_text_and_two_calls(seed):
    path = {"path": "/tmp/a [x]", "text": 'if a < b:\n\tprint("[THINK", \'</s\')\n', "n": 5, "deep": {"on": True}}
    answer = f"[THINK]I think [so], a[0] < b.[/THINK]One moment.[TOOL_CALLS]write[ARGS]{json.dumps(path)}[TOOL_CALLS]ls[ARGS]{{}}"
    thinking, text, _ = mistral(answer, seed)
    assert thinking == "I think [so], a[0] < b."
    assert text == ("One moment.<tool_call>\n<function=write>\n<parameter=path>\n/tmp/a [x]\n</parameter>\n<parameter=text>\n"
                    'if a < b:\n\tprint("[THINK", \'</s\')\n\n</parameter>\n<parameter=n>\n5\n</parameter>\n<parameter=deep>\n{"on": true}'
                    "\n</parameter>\n</function>\n</tool_call>\n<tool_call>\n<function=ls>\n</function>\n</tool_call>\n")


def test_mistral_call_that_was_cut_off_is_text_not_a_call():
    _, text, _ = mistral('Now.[TOOL_CALLS]rm[ARGS]{"path": "/tmp/a', 1)
    assert "<tool_call>" not in text and text.startswith("Now.rm")


def test_mistral_long_call_keeps_the_stream_alive():
    d = MistralDialect(MistralTokenizer())
    d.feed("[TOOL_CALLS]", [9])
    assert d.feed("write", [99]) == [([99], "")]


def test_mistral_history():
    call = {"id": "call_0123456789abcdef", "function": {"name": "ls", "arguments": {"path": "/ä"}}}
    given = [{"role": "system", "content": "a"}, {"role": "user", "content": "b"},
             {"role": "assistant", "content": "", "reasoning_content": "hm", "tool_calls": [call]},
             {"role": "tool", "tool_call_id": call["id"], "content": "x"}, {"role": "system", "content": "c"}]
    before = json.dumps(given)
    out = MistralDialect.messages(given)
    assert json.dumps(given) == before
    assert [m["role"] for m in out] == ["system", "user", "assistant", "tool", "user"]
    made = out[2]["tool_calls"][0]
    assert made["id"] == out[3]["tool_call_id"] and re.fullmatch("[a-zA-Z0-9]{9}", made["id"])
    assert made["function"]["arguments"] == '{"path": "/ä"}' and out[2]["reasoning_content"] == "hm"


def test_mistral_history_that_a_client_shortened():
    def call(*ids):
        return {"role": "assistant", "content": "", "tool_calls": [{"id": i, "function": {"name": "ls"}} for i in ids]}

    def result(i):
        return {"role": "tool", "tool_call_id": i, "content": f"result {i}"}

    out = MistralDialect.messages([result("lost"), call("a", "b"), result("b"), {"role": "user", "content": "go on"},
                                   call("a"), result("a"), result("a"), call("c")])
    assert [(m["role"], m["content"]) for m in out] == [
        ("user", "result lost"), ("assistant", ""), ("tool", "result b"), ("tool", "(no result)"), ("user", "go on"),
        ("assistant", ""), ("tool", "result a"), ("user", "result a"), ("assistant", ""), ("tool", "(no result)")]
    calls = [c["id"] for m in out for c in m.get("tool_calls", ())]
    assert sorted(calls) == sorted(m["tool_call_id"] for m in out if m["role"] == "tool")


@pytest.mark.parametrize(("given", "effort"), [({}, "high"), ({"enable_thinking": False}, "low"), ({"reasoning_effort": "none"}, "low"),
                                               ({"reasoning_effort": "medium"}, "high"), ({"reasoning_effort": "max", "enable_thinking": True}, "max")])
def test_mistral_effort(given, effort):
    assert MistralDialect.template_kwargs({**given, "tools": [1]}) == {"tools": [1], "reasoning_effort": effort}
