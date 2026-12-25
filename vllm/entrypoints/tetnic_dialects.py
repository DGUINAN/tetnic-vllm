"""How models write thinking and tool calls, translated to the one form tetnic reads at the IPC door.

tetnic knows ``<think>`` / ``</think>`` (as token ids in a frame) and ``<tool_call><function=NAME><parameter=KEY>``.
Histories and tool definitions arrive as structured messages, so the model's own chat template writes the prompt;
only the model's answer needs a translation. A model whose template already writes that form has no dialect.
"""
from __future__ import annotations

import hashlib
import json
import re


class GlimmerDialect:
    """Muse Glimmer: messages ``[<|start|>assistant] to=WHO<|message|>BODY<|eom|>``; WHO is ``self`` (thinking),
    ``user`` or ``commentary`` (answer), or the name of a tool whose BODY is an ``<atem:function_calls>`` block."""

    OPEN, CLOSE = "<|start|>", "<|eom|>"  # never forwarded, so their ids can stand for <think> and </think>
    MARKER = re.compile(r"<\|(?:start|message|eom|eot)\|>")
    TAGS = (
        (re.compile(r"</?atem:function_calls>\n?"), ""),
        (re.compile(r'<atem:invoke name="([^"]*)">'), r"<tool_call>\n<function=\1>"),
        (re.compile(r'<atem:parameter name="([^"]*)">'), r"<parameter=\1>\n"),
        (re.compile(r"</atem:parameter>"), "\n</parameter>"),
        (re.compile(r"</atem:invoke>\n?"), "</function>\n</tool_call>\n"),
    )
    UNFINISHED = re.compile(r"<(?:\|[a-z]*\|?|/?(?:a(?:t(?:e(?:m(?::[^>]*)?)?)?)?)?)?$")

    def __init__(self, tokenizer):
        self.think_start, self.think_end = tokenizer.convert_tokens_to_ids([self.OPEN, self.CLOSE])
        self.hidden = set(tokenizer.convert_tokens_to_ids(["<|start|>", "<|message|>", "<|eom|>", "<|eot|>"]))
        self.buffer, self.header, self.who = "", True, "user"

    @staticmethod
    def template_kwargs(kwargs: dict) -> dict:
        """The caller's template settings in the words this template takes (it refuses any other effort)."""
        effort = kwargs.pop("reasoning_effort", None)
        if kwargs.pop("enable_thinking", True) is False or effort in ("none", "minimal"):
            effort = "low"
        elif effort == "max":
            effort = "xhigh"
        return {**kwargs, "reasoning_effort": effort} if effort in ("low", "medium", "high", "xhigh") else kwargs

    @staticmethod
    def messages(messages: list[dict]) -> list[dict]:
        """Name each tool result after the latest call before it with its id. Clients reuse ids ("call_1") across
        turns, and the template alone takes the last such call of the whole chat: wrong, and different every turn."""
        names: dict = {}
        named = []
        for message in messages:
            for call in message.get("tool_calls") or ():
                names[call.get("id")] = call["function"]["name"]
            if message.get("role") == "tool" and not message.get("name"):
                message = {**message, "name": names.get(message.get("tool_call_id"), "tool")}
            named.append(message)
        return named

    def feed(self, text: str, token_ids: list[int], last: bool = False) -> list[tuple[list[int], str]]:
        """The frames (token ids, text) to send for a piece of the model's answer."""
        self.buffer += text
        frames: list[tuple[list[int], str]] = []
        while mark := self.MARKER.search(self.buffer):
            part, self.buffer = self.buffer[: mark.start()], self.buffer[mark.end():]
            if mark[0] == "<|message|>":
                to = re.search(r"to=(\S+)", part)
                self.header, self.who = False, to[1] if to else "user"
                if self.who == "self":
                    frames.append(([self.think_start], "<think>"))
            elif not self.header:
                self._say(part, frames)
                self._close(frames)
        if not self.header:
            held = None if last else self.UNFINISHED.search(self.buffer)
            cut = held.start() if held else len(self.buffer)
            self._say(self.buffer[:cut], frames)
            self.buffer = self.buffer[cut:]
            if last:
                self._close(frames)
        ids = [i for i in token_ids if i not in self.hidden]
        for k, (own, out) in enumerate(frames):  # the ids go with the first piece of text
            if not own:
                frames[k] = (ids, out)
                break
        return frames

    def _say(self, text: str, frames: list):
        if self.who not in ("self", "user", "commentary"):
            for tag, form in self.TAGS:
                text = tag.sub(form, text)
        if text:
            frames.append(([], text))

    def _close(self, frames: list):
        if self.who == "self":
            frames.append(([self.think_end], "</think>"))
        elif self.who == "commentary":
            frames.append(([], "\n\n"))
        self.header = True


class MistralDialect:
    """Mistral (tekken): ``[THINK]...[/THINK]``, the answer, then ``[TOOL_CALLS]NAME[ARGS]{json}`` for every call. The
    arguments are sent on when their JSON is complete; until then the frames carry token ids without text."""

    MARKS = ("[THINK]", "[/THINK]", "[TOOL_CALLS]")
    EFFORT = {"none": "low", "minimal": "low", "low": "low", "medium": "high", "high": "high", "xhigh": "max",
              "max": "max"}

    def __init__(self, tokenizer):
        self.ids = dict(zip(self.MARKS, tokenizer.convert_tokens_to_ids(list(self.MARKS))))
        self.think_start, self.think_end = self.ids["[THINK]"], self.ids["[/THINK]"]
        self.at: list[str] = []  # the marks among the token ids so far that the text has not shown yet
        self.buffer, self.call = "", None

    @classmethod
    def template_kwargs(cls, kwargs: dict) -> dict:
        """The model takes only three efforts and has no switch for thinking."""
        effort = kwargs.pop("reasoning_effort", None)
        if kwargs.pop("enable_thinking", True) is False:
            effort = "none"
        return {**kwargs, "reasoning_effort": cls.EFFORT.get(effort, "high")}

    @staticmethod
    def messages(messages: list[dict]) -> list[dict]:
        """As Mistral's library wants them: arguments as JSON text, call ids of nine letters or digits, no system message
        after the conversation has begun, and exactly one result for every call (a client may have shortened the
        history: a result without its call becomes a user message, a call without its result gets an empty one)."""
        def short(call_id) -> str:
            return hashlib.sha256(str(call_id).encode()).hexdigest()[:9]

        def close():
            out.extend({"role": "tool", "tool_call_id": i, "content": "(no result)"} for i in waiting)
            waiting.clear()

        begun, out, waiting = False, [], []
        for message in messages:
            message = dict(message)
            if message["role"] == "tool":
                i = short(message.get("tool_call_id"))
                if i in waiting:
                    waiting.remove(i)
                    message["tool_call_id"] = i
                else:
                    close()
                    message = {"role": "user", "content": message.get("content")}
                out.append(message)
                continue
            close()
            if message["role"] not in ("system", "developer"):
                begun = True
            elif begun:
                message["role"] = "user"
            if message.get("tool_calls"):
                calls = []
                for call in message["tool_calls"]:
                    arguments = call["function"].get("arguments") or {}
                    if not isinstance(arguments, str):
                        arguments = json.dumps(arguments, ensure_ascii=False)
                    calls.append({"type": "function", "id": short(call.get("id")),
                                  "function": {"name": call["function"]["name"], "arguments": arguments}})
                message["tool_calls"] = calls
                waiting = [call["id"] for call in calls]
            out.append(message)
        close()
        return out

    def feed(self, text: str, token_ids: list[int], last: bool = False) -> list[tuple[list[int], str]]:
        """The frames (token ids, text) to send for a piece of the model's answer."""
        self.at += [mark for i in token_ids for mark in self.MARKS if self.ids[mark] == i]
        self.buffer += text
        frames: list[tuple[list[int], str]] = []
        while self.at and (cut := self.buffer.find(self.at[0])) >= 0:
            mark = self.at.pop(0)
            self._say(self.buffer[:cut], frames)
            self.buffer = self.buffer[cut + len(mark):]
            self._end_call(frames)
            if mark == "[TOOL_CALLS]":
                self.call = ""
            else:
                frames.append(([self.ids[mark]], "<think>" if mark == "[THINK]" else "</think>"))
        held = 0
        if self.at and not last:  # the beginning of a mark whose token has arrived before its text
            held = max((n for n in range(1, len(self.at[0])) if self.buffer.endswith(self.at[0][:n])), default=0)
        self._say(self.buffer[: len(self.buffer) - held], frames)
        self.buffer = self.buffer[len(self.buffer) - held:]
        if last:
            self._end_call(frames)
        ids = [i for i in token_ids if i not in self.ids.values()]
        for k, (own, out) in enumerate(frames):
            if not own:
                frames[k] = (ids, out)
                return frames
        return [*frames, (ids, "")] if ids else frames

    def _say(self, text: str, frames: list):
        if self.call is not None:
            self.call += text
        elif text:
            frames.append(([], text))

    def _end_call(self, frames: list):
        if self.call is None:
            return
        name, _, arguments = self.call.partition("[ARGS]")
        self.call = None
        try:
            fields = json.loads(arguments or "{}", strict=False).items()
        except (ValueError, AttributeError):  # cut off by max_tokens, or not an object: shown, never run
            frames.append(([], f"{name}{arguments}"))
            return
        parameters = "".join(
            f"<parameter={k}>\n{v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)}\n</parameter>\n"
            for k, v in fields)
        frames.append(([], f"<tool_call>\n<function={name.strip()}>\n{parameters}</function>\n</tool_call>\n"))


DIALECTS = {"muse_glimmer": GlimmerDialect, "muse_glimmer_text": GlimmerDialect,
            "pixtral": MistralDialect}  # what vLLM calls every model in Mistral's own format with a vision part
