"""Incremental Mistral v13+ ``[TOOL_CALLS]name[ARGS]{...}`` output parsing.

The Mistral v15 checkpoint template has no closing marker after a call's arguments.  The
argument boundary is therefore the end of its first complete JSON object, not the next
bracket-shaped string.  This parser keeps a small JSON structural scanner across deltas so
brackets, escapes and marker-looking text inside JSON strings remain argument data.

It is deliberately separate from the XML/Hy4 parser in :mod:`serve.frontend`.  The server
selects it only for the ``mistral5`` architecture.  Malformed or truncated calls raise
:class:`Mistral5ToolError`; marker text is never silently returned as an answer.
"""
from __future__ import annotations

import json

from serve.frontend import Event, ToolCall

TOOL_CALLS = "[TOOL_CALLS]"
ARGS = "[ARGS]"
THINK_OPENS = ("[THINK]", "<think>")
THINK_CLOSES = ("[/THINK]", "</think>")
MAX_NAME = 4096


class Mistral5ToolError(ValueError):
    """The model emitted a Mistral tool envelope this server cannot honour safely."""


def _hold(text: str, markers: tuple[str, ...]) -> int:
    """Length of the longest suffix which may become one of ``markers`` with more input."""
    best = 0
    for marker in markers:
        for n in range(1, len(marker)):
            if text.endswith(marker[:n]):
                best = max(best, n)
    return best


def _first(text: str, markers: tuple[str, ...]) -> int:
    positions = [text.find(marker) for marker in markers]
    positions = [position for position in positions if position >= 0]
    return min(positions) if positions else -1


class Mistral5OutputParser:
    """Streaming parser with the same event surface as ``frontend.OutputParser``.

    ``tool_start`` and raw JSON ``tool_args`` events are emitted when ``stream_tools`` is
    true.  Every complete call also produces one final ``tool_call`` with the same call ID
    and a decoded argument dictionary.  ``state``, ``buf``, ``pending``, ``rescued`` and
    ``refused`` are retained for the server's generation-budget and accounting paths.
    """

    def __init__(self, thinking: bool = True, tools: list[dict] | None = None,
                 stream_tools: bool = False, **_ignored):
        self.state = "reasoning" if thinking else "content"
        self.buf = ""
        self.schemas = {tool.get("name"): tool for tool in tools or []}
        self.stream_tools = stream_tools
        self.opener = thinking
        self.pending: list = []
        self.rescued = 0
        self.refused = 0
        self.call: ToolCall | None = None
        self._reset_json()

    def _reset_json(self) -> None:
        self._args_raw = ""
        self._json_started = False
        self._json_stack: list[str] = []
        self._json_string = False
        self._json_escaped = False

    def _text(self, kind: str, text: str, out: list[Event]) -> None:
        if text:
            out.append(Event(kind, text))

    def _open_call(self, out: list[Event]) -> None:
        if not self.schemas:
            raise Mistral5ToolError(
                "Mistral 5 emitted [TOOL_CALLS], but this request declared no tools; "
                "the marker was not returned as content")
        self.state = "name"
        self.call = None
        self._reset_json()

    def _begin_arguments(self, name: str, out: list[Event]) -> None:
        name = name.strip()
        if not name:
            raise Mistral5ToolError("Mistral 5 tool call has an empty function name")
        if name not in self.schemas:
            raise Mistral5ToolError(f"Mistral 5 tool call names undeclared function {name!r}")
        self.call = ToolCall(name=name, arguments={})
        self.state = "args"
        self._reset_json()
        if self.stream_tools:
            out.append(Event("tool_start", call=self.call))

    def _feed_reasoning(self, out: list[Event]) -> bool:
        """Consume one reasoning-step; return False when more input is needed."""
        if self.opener:
            for marker in THINK_OPENS:
                if self.buf.startswith(marker):
                    self.buf = self.buf[len(marker):]
                    self.opener = False
                    return True
            if any(marker.startswith(self.buf) for marker in THINK_OPENS):
                return False
            self.opener = False

        close = _first(self.buf, THINK_CLOSES)
        tool = self.buf.find(TOOL_CALLS)
        if tool >= 0 and (close < 0 or tool < close):
            self._text("reasoning", self.buf[:tool], out)
            self.buf = self.buf[tool + len(TOOL_CALLS):]
            self._open_call(out)
            return True
        if close >= 0:
            self._text("reasoning", self.buf[:close], out)
            marker = next(marker for marker in THINK_CLOSES if self.buf.startswith(marker, close))
            self.buf = self.buf[close + len(marker):]
            self.state = "content"
            return True

        keep = _hold(self.buf, (TOOL_CALLS,) + THINK_CLOSES)
        self._text("reasoning", self.buf[:len(self.buf) - keep], out)
        self.buf = self.buf[len(self.buf) - keep:] if keep else ""
        return False

    def _feed_content(self, out: list[Event]) -> bool:
        tool = self.buf.find(TOOL_CALLS)
        if tool >= 0:
            self._text("content", self.buf[:tool], out)
            self.buf = self.buf[tool + len(TOOL_CALLS):]
            self._open_call(out)
            return True
        keep = _hold(self.buf, (TOOL_CALLS,))
        self._text("content", self.buf[:len(self.buf) - keep], out)
        self.buf = self.buf[len(self.buf) - keep:] if keep else ""
        return False

    def _feed_between(self, out: list[Event]) -> bool:
        """Hold whitespace after a call until we know whether another call follows."""
        stripped = self.buf.lstrip()
        whitespace = self.buf[:len(self.buf) - len(stripped)]
        if not stripped:
            return False
        if stripped.startswith(TOOL_CALLS):
            self.buf = stripped[len(TOOL_CALLS):]
            self._open_call(out)
            return True
        if TOOL_CALLS.startswith(stripped):
            return False
        if whitespace:
            self._text("content", whitespace, out)
            self.buf = stripped
        self.state = "content"
        return True

    def _feed_name(self, out: list[Event]) -> bool:
        args_at = self.buf.find(ARGS)
        another = self.buf.find(TOOL_CALLS)
        if another >= 0 and (args_at < 0 or another < args_at):
            raise Mistral5ToolError("Mistral 5 tool call has no [ARGS] before the next [TOOL_CALLS]")
        if args_at < 0:
            if len(self.buf) > MAX_NAME:
                raise Mistral5ToolError("Mistral 5 tool function name is too long or has no [ARGS]")
            return False
        name = self.buf[:args_at]
        self.buf = self.buf[args_at + len(ARGS):]
        self._begin_arguments(name, out)
        return True

    def _feed_args(self, out: list[Event]) -> bool:
        """Consume through the root object's closing brace, or all currently available text."""
        consumed = 0
        complete = False
        for i, char in enumerate(self.buf):
            consumed = i + 1
            if not self._json_started:
                if char.isspace():
                    continue
                if char != "{":
                    raise Mistral5ToolError("Mistral 5 tool arguments must be one JSON object")
                self._json_started = True
                self._json_stack = ["}"]
                continue
            if self._json_string:
                if self._json_escaped:
                    self._json_escaped = False
                elif char == "\\":
                    self._json_escaped = True
                elif char == '"':
                    self._json_string = False
                continue
            if char == '"':
                self._json_string = True
            elif char == "{":
                self._json_stack.append("}")
            elif char == "[":
                self._json_stack.append("]")
            elif char in ("}", "]"):
                if not self._json_stack or char != self._json_stack[-1]:
                    raise Mistral5ToolError("Mistral 5 tool arguments have mismatched JSON brackets")
                self._json_stack.pop()
                if not self._json_stack:
                    complete = True
                    break

        chunk = self.buf[:consumed]
        self.buf = self.buf[consumed:]
        self._args_raw += chunk
        if chunk and self.stream_tools:
            out.append(Event("tool_args", chunk, call=self.call))
        if not complete:
            return False

        try:
            arguments = json.loads(self._args_raw)
        except (TypeError, ValueError) as exc:
            raise Mistral5ToolError(f"Mistral 5 tool arguments are invalid JSON: {exc}") from None
        if not isinstance(arguments, dict):
            raise Mistral5ToolError("Mistral 5 tool arguments must decode to a JSON object")
        assert self.call is not None
        self.call.arguments = arguments
        out.append(Event("tool_call", call=self.call))
        self.call = None
        self.state = "between"
        self._reset_json()
        return True

    def feed_control(self, marker: str) -> list[Event]:
        """Handle a real Tekken control token without letting plain text trigger markers."""
        out: list[Event] = []
        if marker == "[THINK]":
            if self.state == "reasoning" and self.opener:
                self.opener = False
            return out
        if marker == "[/THINK]":
            if self.state == "reasoning":
                if self.buf:
                    self._text("reasoning", self.buf, out)
                    self.buf = ""
                self.opener = False
                self.state = "content"
                return out
            if self.state in ("name", "args"):
                raise Mistral5ToolError(
                    f"Mistral 5 closed thinking inside a tool call ({self.state})")
            return out
        if marker == TOOL_CALLS:
            if self.state == "reasoning":
                if self.buf:
                    self._text("reasoning", self.buf, out)
                    self.buf = ""
                self.opener = False
                self._open_call(out)
                return out
            if self.state == "content":
                if self.buf:
                    self._text("content", self.buf, out)
                    self.buf = ""
                self._open_call(out)
                return out
            if self.state == "between":
                if self.buf.lstrip():
                    self._text("content", self.buf, out)
                self.buf = ""
                self._open_call(out)
                return out
            if self.state == "name":
                raise Mistral5ToolError("Mistral 5 tool call has no [ARGS] before the next [TOOL_CALLS]")
            if self.state == "args":
                raise Mistral5ToolError("Mistral 5 tool arguments are incomplete before the next [TOOL_CALLS]")
            raise Mistral5ToolError(f"unknown Mistral 5 parser state {self.state!r}")
        if marker == ARGS:
            if self.state == "name":
                name = self.buf
                self.buf = ""
                self._begin_arguments(name, out)
                return out
            raise Mistral5ToolError(f"Mistral 5 emitted [ARGS] in unexpected parser state {self.state!r}")
        raise Mistral5ToolError(f"unknown Mistral 5 control marker {marker!r}")

    def feed_plain(self, delta: str) -> list[Event]:
        """Handle decoded non-control text without interpreting literal marker strings as control."""
        if not delta:
            return []
        out: list[Event] = []
        if self.state == "reasoning":
            self.opener = False
            if self.buf:
                self._text("reasoning", self.buf, out)
                self.buf = ""
            self._text("reasoning", delta, out)
            return out
        if self.state == "content":
            if self.buf:
                self._text("content", self.buf, out)
                self.buf = ""
            self._text("content", delta, out)
            return out
        if self.state == "between":
            self.buf += delta
            if not self.buf.lstrip():
                return out
            self._text("content", self.buf, out)
            self.buf = ""
            self.state = "content"
            return out
        if self.state == "name":
            self.buf += delta
            if len(self.buf) > MAX_NAME:
                raise Mistral5ToolError("Mistral 5 tool function name is too long or has no [ARGS]")
            return out
        if self.state == "args":
            self.buf += delta
            while self.state == "args":
                if not self._feed_args(out):
                    break
            if self.state == "between" and self.buf and self.buf.lstrip():
                self._text("content", self.buf, out)
                self.buf = ""
                self.state = "content"
            return out
        raise Mistral5ToolError(f"unknown Mistral 5 parser state {self.state!r}")

    def feed(self, delta: str) -> list[Event]:
        self.buf += delta
        out: list[Event] = []
        while True:
            if self.state == "reasoning":
                more = self._feed_reasoning(out)
            elif self.state == "content":
                more = self._feed_content(out)
            elif self.state == "between":
                more = self._feed_between(out)
            elif self.state == "name":
                more = self._feed_name(out)
            elif self.state == "args":
                more = self._feed_args(out)
            else:
                raise Mistral5ToolError(f"unknown Mistral 5 parser state {self.state!r}")
            if not more:
                return out

    def finish(self, reason: str | None = None) -> list[Event]:
        """Flush plain text, or reject an incomplete tool envelope explicitly.

        Cancellation/disconnection preserves the original control flow and drops an unfinished
        call.  A natural stop or length limit in a call is an error rather than raw marker text
        or a fabricated argument object.
        """
        interrupted = reason in ("cancel", "disconnect", "error")
        if self.state in ("name", "args"):
            self.buf = ""
            if interrupted:
                return []
            raise Mistral5ToolError(
                f"Mistral 5 output ended inside a tool call ({self.state}); no malformed call was returned")
        out: list[Event] = []
        if self.state == "between":
            self._text("content", self.buf, out)
            self.buf = ""
            self.state = "content"
        if self.buf:
            markers = ((TOOL_CALLS,) + THINK_CLOSES + (THINK_OPENS if self.state == "reasoning" else ()))
            if not interrupted and any(marker.startswith(self.buf) for marker in markers):
                raise Mistral5ToolError("Mistral 5 output ended inside a control marker; no partial marker was returned")
            self._text(self.state, self.buf, out)
            self.buf = ""
        return out


def mistral5_template_caps(template) -> dict[str, bool]:
    """Probe a Mistral template with the bracket parser, only when the service selected this family.

    This mirrors ``ChatTemplate._detect_caps``' public capability names without making any other
    family's template detection depend on Mistral marker strings.
    """
    def render(messages, tools=None):
        try:
            return template.render(messages, tools=tools)
        except Exception:
            return ""

    user = {"role": "user", "content": "strata_caps_user"}
    tools = [{"name": f"strata_caps_call_{i}", "description": "strata_caps_description",
              "parameters": {"type": "object", "properties": {"arg": {"type": "string"}}}}
             for i in range(2)]
    tool_prompt = render([user], tools)

    def calls_supported(count):
        calls = [{"name": f"strata_caps_call_{i}", "arguments": {"arg": f"strata_caps_arg_{i}"}}
                 for i in range(count)]
        messages = [user, {"role": "assistant", "content": "",
                           "tool_calls": [{"function": call} for call in calls]}]
        replies = [f"strata_caps_result_{i}" for i in range(count)]
        messages += [{"role": "tool", "content": reply} for reply in replies] + [user]
        prompt = render(messages, tools)
        start = prompt.find(TOOL_CALLS)
        end = prompt.find("</s>", start) if start >= 0 else -1
        if start < 0 or end < 0:
            return False
        try:
            parser = Mistral5OutputParser(thinking=False, tools=tools)
            events = parser.feed(prompt[start:end]) + parser.finish("stop")
        except ValueError:
            return False
        parsed = [event.call for event in events if event.kind == "tool_call"]
        return [{"name": call.name, "arguments": call.arguments} for call in parsed] == calls \
            and all(reply in prompt for reply in replies)

    history = [user, {"role": "assistant", "content": "strata_caps_answer",
                      "reasoning_content": "strata_caps_reasoning"}, user]
    markers = "[TOOL_CALLS]" in template.source and "[ARGS]" in template.source
    return {
        "supports_tools": markers and all(s in tool_prompt for s in (
            "strata_caps_call_0", "strata_caps_description", "[AVAILABLE_TOOLS]")),
        "supports_tool_calls": calls_supported(1),
        "supports_system_role": "strata_caps_system" in render(
            [{"role": "system", "content": "strata_caps_system"}, user]),
        "supports_parallel_tool_calls": calls_supported(2),
        "supports_preserve_reasoning": "strata_caps_reasoning" in render(history),
    }
