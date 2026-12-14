"""Qwen4-35B-A3B prompt/delta encoder (matching chat_template.jinja with anti-injection)
and streaming output parser for <think>...</think> and <tool_call>...</tool_call>.
"""
from __future__ import annotations

import base64
import json
import re
import tempfile
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .tokenizer import IncrementalUtf8Decoder, Qwen4Tokenizer


def normalize_effort(reasoning: Any, default: str = "high") -> str:
    """Map OpenAI Responses API reasoning config to Qwen4 effort levels."""
    if reasoning is None:
        return default
    eff = reasoning.get("effort") if isinstance(reasoning, dict) else str(reasoning)
    if eff is None:
        return default
    eff_s = str(eff).strip().lower()
    mapping = {
        "off": "off",
        "none": "off",
        "false": "off",
        "minimal": "low",
        "low": "low",
        "medium": "high",
        "high": "high",
        "xhigh": "xhigh",
    }
    return mapping.get(eff_s, default)


def _normalize_tool_spec(tool: dict[str, Any]) -> dict[str, Any]:
    """Convert OpenAI Responses API function tool shape into Qwen4's <tools> JSON schema."""
    if tool.get("type") == "function" and "function" in tool and isinstance(tool["function"], dict):
        return tool
    if tool.get("type") == "function":
        fn: dict[str, Any] = {"name": tool.get("name", "")}
        if tool.get("description") is not None:
            fn["description"] = tool["description"]
        if tool.get("parameters") is not None:
            fn["parameters"] = tool["parameters"]
        if tool.get("strict") is not None:
            fn["strict"] = tool["strict"]
        return {"type": "function", "function": fn}
    if "function" in tool and isinstance(tool["function"], dict):
        return {"type": "function", "function": tool["function"]}
    return {"type": "function", "function": tool}


def render_tools_block(tools: list[dict[str, Any]]) -> str:
    lines = [
        "# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
        "You are provided with function signatures within <tools></tools> XML tags:\n<tools>"
    ]
    for tool in tools:
        lines.append(json.dumps(_normalize_tool_spec(tool), ensure_ascii=False))
    lines.append(
        "</tools>\n\nIf you choose to call a function, use exactly this format:\n"
        "<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n"
        "{parameter-value}\n</parameter>\n</function>\n</tool_call>"
    )
    return "\n".join(lines)


def _materialize_image(url: str, temp_dir: Path) -> str:
    """Resolve an `input_image` image_url (file path, file://, or data: URI) to a local file."""
    if url.startswith("data:"):
        # data:image/png;base64,...
        header, _, payload = url.partition(",")
        ext = ".png"
        if "jpeg" in header or "jpg" in header:
            ext = ".jpg"
        elif "webp" in header:
            ext = ".webp"
        elif "bmp" in header:
            ext = ".bmp"
        raw = base64.b64decode(payload)
        out = temp_dir / f"img_{uuid.uuid4().hex}{ext}"
        out.write_bytes(raw)
        return str(out)
    if url.startswith("file://"):
        return url[len("file://") :]
    return url


def _encode_content_parts(
    tok: Qwen4Tokenizer,
    content: Any,
    images_out: list[str],
    image_temp_dir: Path,
) -> list[int]:
    if content is None:
        return []
    if isinstance(content, str):
        return tok.encode_data(content)
    if isinstance(content, list):
        ids: list[int] = []
        for part in content:
            if isinstance(part, str):
                ids.extend(tok.encode_data(part))
                continue
            if not isinstance(part, dict):
                ids.extend(tok.encode_data(json.dumps(part, ensure_ascii=False)))
                continue
            ptype = part.get("type")
            if ptype in ("text", "input_text", "output_text", "summary_text"):
                txt = part.get("text")
                if txt:
                    ids.extend(tok.encode_data(str(txt)))
            elif ptype in ("input_image", "image", "image_url"):
                img_url = part.get("image_url") or part.get("url") or part.get("path")
                if isinstance(img_url, dict):
                    img_url = img_url.get("url")
                if not img_url or not isinstance(img_url, str):
                    raise ValueError(f"Missing image_url in content part: {part!r}")
                images_out.append(_materialize_image(img_url, image_temp_dir))
                ids.extend([tok.id_vision_start, tok.id_image_pad, tok.id_vision_end])
            else:
                # Preserve unknown parts safely as JSON text
                ids.extend(tok.encode_data(json.dumps(part, ensure_ascii=False)))
        return ids
    return tok.encode_data(json.dumps(content, ensure_ascii=False))


def _encode_tool_call_item(tok: Qwen4Tokenizer, name: str, arguments: Any) -> list[int]:
    """Encode an assistant function_call into Qwen4's native <tool_call> token sequence."""
    ids: list[int] = [tok.id_tool_call_start]
    ids.extend(tok.encode_data(f"\n<function={name}>\n"))
    parsed_args = arguments
    if isinstance(parsed_args, str):
        s = parsed_args.strip()
        if s:
            try:
                parsed_args = json.loads(s)
            except json.JSONDecodeError:
                parsed_args = {"raw": parsed_args}
        else:
            parsed_args = {}
    if isinstance(parsed_args, dict):
        for k, v in parsed_args.items():
            k_str = k if isinstance(k, str) else json.dumps(k, ensure_ascii=False)
            v_str = v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)
            ids.extend(tok.encode_data(f"<parameter={k_str}>\n{v_str}\n</parameter>\n"))
    ids.extend(tok.encode_data("</function>\n"))
    ids.append(tok.id_tool_call_end)
    return ids


def _responses_items_to_turns(raw_input: Any) -> list[dict[str, Any]]:
    """Normalize OpenAI Responses API `input` (str or list of items) into ordered turns.

    Coalesces consecutive assistant items (`reasoning`, assistant `message`, `function_call`)
    into a single Qwen4 assistant turn, and maps `function_call_output` to `tool` turns.
    """
    if raw_input is None:
        return []
    if isinstance(raw_input, str):
        return [{"role": "user", "content": raw_input}]
    if not isinstance(raw_input, list):
        raise ValueError(f"Unsupported input type: {type(raw_input).__name__}")

    turns: list[dict[str, Any]] = []

    def ensure_assistant_turn() -> dict[str, Any]:
        if turns and turns[-1]["role"] == "assistant" and turns[-1].get("_open_assistant"):
            return turns[-1]
        t: dict[str, Any] = {
            "role": "assistant",
            "reasoning": [],
            "content_parts": [],
            "tool_calls": [],
            "_open_assistant": True,
        }
        turns.append(t)
        return t

    def close_assistant() -> None:
        if turns and turns[-1].get("_open_assistant"):
            turns[-1].pop("_open_assistant", None)

    for item in raw_input:
        if isinstance(item, str):
            close_assistant()
            turns.append({"role": "user", "content": item})
            continue
        if not isinstance(item, dict):
            raise ValueError(f"Invalid input item: {item!r}")

        itype = item.get("type")
        role = item.get("role")

        if itype == "reasoning":
            at = ensure_assistant_turn()
            summary = item.get("summary") or item.get("content") or []
            if isinstance(summary, str):
                at["reasoning"].append(summary)
            elif isinstance(summary, list):
                for s in summary:
                    if isinstance(s, str):
                        at["reasoning"].append(s)
                    elif isinstance(s, dict) and s.get("text"):
                        at["reasoning"].append(str(s["text"]))
            continue

        if itype == "function_call":
            at = ensure_assistant_turn()
            at["tool_calls"].append(
                {
                    "call_id": item.get("call_id") or item.get("id") or "",
                    "name": item.get("name") or "",
                    "arguments": item.get("arguments"),
                }
            )
            continue

        if itype == "function_call_output":
            close_assistant()
            turns.append(
                {
                    "role": "tool",
                    "tool_call_id": item.get("call_id") or "",
                    "content": item.get("output", ""),
                }
            )
            continue

        if itype == "item_reference":
            # Item references are already captured in previous_response_id state.
            continue

        # Standard message item (either explicit type="message" or role-only shorthand)
        if role in ("system", "developer"):
            close_assistant()
            turns.append({"role": "system", "content": item.get("content", "")})
        elif role == "user":
            close_assistant()
            turns.append({"role": "user", "content": item.get("content", "")})
        elif role == "tool":
            close_assistant()
            turns.append(
                {
                    "role": "tool",
                    "tool_call_id": item.get("tool_call_id") or item.get("call_id") or "",
                    "content": item.get("content", ""),
                }
            )
        elif role == "assistant":
            at = ensure_assistant_turn()
            c = item.get("content")
            if isinstance(c, str):
                if c:
                    at["content_parts"].append({"type": "text", "text": c})
            elif isinstance(c, list):
                at["content_parts"].extend(c)
            for tc in item.get("tool_calls") or []:
                fn = tc.get("function") if isinstance(tc.get("function"), dict) else tc
                at["tool_calls"].append(
                    {
                        "call_id": tc.get("id") or tc.get("call_id") or "",
                        "name": fn.get("name", ""),
                        "arguments": fn.get("arguments"),
                    }
                )
        else:
            raise ValueError(f"Unsupported Responses API input item: type={itype!r} role={role!r}")

    close_assistant()
    return turns


@dataclass
class EncodedPrompt:
    token_ids: list[int]
    images: list[str] = field(default_factory=list)
    effort: str = "high"


def encode_full_prompt(
    tok: Qwen4Tokenizer,
    *,
    instructions: str | None,
    raw_input: Any,
    tools: list[dict[str, Any]] | None,
    effort: str = "high",
    image_temp_dir: Path | None = None,
) -> EncodedPrompt:
    """Encode a full initial Responses API request into Qwen4 token IDs."""
    img_dir = image_temp_dir or Path(tempfile.gettempdir())
    images: list[str] = []
    ids: list[int] = []

    # 1. Mandatory Qwen4 header system block (reasoning effort + tools)
    header = f"Reasoning effort is set to {effort}."
    if tools:
        header += "\n\n" + render_tools_block(tools)
    ids.append(tok.id_im_start)
    ids.extend(tok.encode_data(f"system\n{header}"))
    ids.append(tok.id_im_end)
    ids.extend(tok.encode_data("\n"))

    # 2. Optional top-level `instructions` (Responses API system prompt)
    if instructions:
        ids.append(tok.id_im_start)
        ids.extend(tok.encode_data("system\n"))
        ids.extend(tok.encode_data(instructions))
        ids.append(tok.id_im_end)
        ids.extend(tok.encode_data("\n"))

    # 3. Turns from `input`
    turns = _responses_items_to_turns(raw_input)
    ids.extend(_encode_turns(tok, turns, effort, images, img_dir))

    # 4. Generation prompt
    ids.extend(_encode_generation_prompt(tok, effort))
    return EncodedPrompt(token_ids=ids, images=images, effort=effort)


def encode_delta_prompt(
    tok: Qwen4Tokenizer,
    *,
    raw_input: Any,
    effort: str = "high",
    prev_ended_with_im_end: bool = True,
    image_temp_dir: Path | None = None,
) -> EncodedPrompt:
    """Encode ONLY the delta items appended after an existing `previous_response_id`."""
    img_dir = image_temp_dir or Path(tempfile.gettempdir())
    images: list[str] = []
    ids: list[int] = []

    # Close previous assistant turn (`<|im_end|>` was already generated & fed on normal stop)
    if not prev_ended_with_im_end:
        ids.append(tok.id_im_end)
    ids.extend(tok.encode_data("\n"))

    turns = _responses_items_to_turns(raw_input)
    ids.extend(_encode_turns(tok, turns, effort, images, img_dir))
    ids.extend(_encode_generation_prompt(tok, effort))
    return EncodedPrompt(token_ids=ids, images=images, effort=effort)


def _encode_turns(
    tok: Qwen4Tokenizer,
    turns: list[dict[str, Any]],
    effort: str,
    images_out: list[str],
    img_dir: Path,
) -> list[int]:
    ids: list[int] = []
    for turn in turns:
        role = turn["role"]
        if role in ("system", "user"):
            ids.append(tok.id_im_start)
            ids.extend(tok.encode_data(f"{role}\n"))
            ids.extend(_encode_content_parts(tok, turn.get("content"), images_out, img_dir))
            ids.append(tok.id_im_end)
            ids.extend(tok.encode_data("\n"))
        elif role == "tool":
            ids.append(tok.id_im_start)
            ids.extend(tok.encode_data("tool\n"))
            ids.extend(_encode_content_parts(tok, turn.get("content"), images_out, img_dir))
            ids.extend(tok.encode_data("\n"))
            ids.append(tok.id_im_end)
            ids.extend(tok.encode_data("\n"))
        elif role == "assistant":
            ids.append(tok.id_im_start)
            ids.extend(tok.encode_data("assistant\n"))
            ids.append(tok.id_think_start)
            reasoning_txt = "\n".join(r for r in turn.get("reasoning", []) if r).strip()
            if effort == "off" and not reasoning_txt:
                ids.append(tok.id_think_end)
            else:
                if reasoning_txt:
                    ids.extend(tok.encode_data(reasoning_txt))
                ids.append(tok.id_think_end)
            parts = turn.get("content_parts") or []
            if parts:
                ids.extend(_encode_content_parts(tok, parts, images_out, img_dir))
            for tc in turn.get("tool_calls") or []:
                ids.extend(_encode_tool_call_item(tok, tc["name"], tc.get("arguments")))
            ids.append(tok.id_im_end)
            ids.extend(tok.encode_data("\n"))
    return ids


def _encode_generation_prompt(tok: Qwen4Tokenizer, effort: str) -> list[int]:
    ids = [tok.id_im_start]
    ids.extend(tok.encode_data("assistant\n"))
    ids.append(tok.id_think_start)
    if effort == "off":
        ids.append(tok.id_think_end)
    return ids


# ---------------------------------------------------------------------------
# Streaming Qwen4 output parser: <think>...</think> + text + <tool_call>...</tool_call>
# ---------------------------------------------------------------------------


@dataclass
class ParsedToolCall:
    call_id: str
    name: str
    arguments_json: str


@dataclass
class StreamEvent:
    kind: str  # "reasoning_delta" | "text_delta" | "tool_call"
    text: str = ""
    tool_call: ParsedToolCall | None = None


_FN_RE = re.compile(r"<function\s*=\s*([^>\s]+)\s*>(.*?)(?:</function>|$)", re.DOTALL)
_PARAM_RE = re.compile(r"<parameter\s*=\s*([^>\s]+)\s*>(.*?)</parameter>", re.DOTALL)
_INVOKE_RE = re.compile(r'<invoke\s+name="([^"]+)"\s*>(.*?)(?:</invoke>|$)', re.DOTALL)
_INVOKE_PARAM_RE = re.compile(r'<parameter\s+name="([^"]+)"\s*>(.*?)</parameter>', re.DOTALL)


def _coerce_param_value(raw_val: str, prop_schema: dict[str, Any] | None) -> Any:
    """Coerce XML parameter text using the tool's JSON Schema property type when available."""
    # Qwen4 format puts a newline right after <parameter=k> and right before </parameter>
    val = raw_val
    if val.startswith("\n"):
        val = val[1:]
    if val.endswith("\n"):
        val = val[:-1]

    if not prop_schema or not isinstance(prop_schema, dict):
        return val

    ptype = prop_schema.get("type")
    if isinstance(ptype, list):
        non_null = [t for t in ptype if t != "null"]
        ptype = non_null[0] if non_null else None

    if ptype == "string":
        return val
    s = val.strip()
    if ptype == "integer":
        try:
            return int(s)
        except ValueError:
            return val
    if ptype == "number":
        try:
            return float(s)
        except ValueError:
            return val
    if ptype == "boolean":
        if s.lower() == "true":
            return True
        if s.lower() == "false":
            return False
        return val
    if ptype in ("array", "object"):
        try:
            return json.loads(s)
        except json.JSONDecodeError:
            return val
    return val


def parse_tool_call_body(body: str, tool_schemas: dict[str, dict[str, Any]]) -> list[ParsedToolCall]:
    """Parse the inner text of a `<tool_call>...</tool_call>` block."""
    results: list[ParsedToolCall] = []
    stripped = body.strip()
    if not stripped:
        return results

    # 1. Native Qwen4 XML: <function=NAME><parameter=K>V</parameter></function>
    fn_matches = list(_FN_RE.finditer(stripped))
    if fn_matches:
        for fm in fn_matches:
            name = fm.group(1).strip()
            inner = fm.group(2)
            props = (tool_schemas.get(name) or {}).get("properties") or {}
            args: dict[str, Any] = {}
            for pm in _PARAM_RE.finditer(inner):
                k = pm.group(1).strip()
                args[k] = _coerce_param_value(pm.group(2), props.get(k))
            results.append(
                ParsedToolCall(
                    call_id=f"call_{uuid.uuid4().hex[:24]}",
                    name=name,
                    arguments_json=json.dumps(args, ensure_ascii=False),
                )
            )
        return results

    # 2. Claude-style invoke dialect fallback: <invoke name="NAME"><parameter name="K">V</parameter></invoke>
    inv_matches = list(_INVOKE_RE.finditer(stripped))
    if inv_matches:
        for im in inv_matches:
            name = im.group(1).strip()
            inner = im.group(2)
            props = (tool_schemas.get(name) or {}).get("properties") or {}
            args = {}
            for pm in _INVOKE_PARAM_RE.finditer(inner):
                k = pm.group(1).strip()
                args[k] = _coerce_param_value(pm.group(2), props.get(k))
            results.append(
                ParsedToolCall(
                    call_id=f"call_{uuid.uuid4().hex[:24]}",
                    name=name,
                    arguments_json=json.dumps(args, ensure_ascii=False),
                )
            )
        return results

    # 3. JSON fallback: {"name": "...", "arguments": {...}}
    try:
        obj = json.loads(stripped)
        if isinstance(obj, dict) and obj.get("name"):
            name = str(obj["name"])
            raw_args = obj.get("arguments", {})
            args_json = raw_args if isinstance(raw_args, str) else json.dumps(raw_args, ensure_ascii=False)
            results.append(
                ParsedToolCall(
                    call_id=f"call_{uuid.uuid4().hex[:24]}",
                    name=name,
                    arguments_json=args_json,
                )
            )
    except json.JSONDecodeError:
        pass
    return results


class Qwen4StreamParser:
    """Token-ID-aware streaming parser for Qwen4 outputs.

    Because `<think>`, `</think>`, `<tool_call>`, `</tool_call>`, `<|im_end|>` are
    dedicated special token IDs in Qwen4, state transitions happen directly on exact
    token IDs (zero ambiguity with code containing literal strings), with a small text
    fallback if a tag ever appears split as plain text.
    """

    def __init__(
        self,
        tok: Qwen4Tokenizer,
        *,
        thinking_open: bool,
        tools: list[dict[str, Any]] | None = None,
    ) -> None:
        self._tok = tok
        self._dec = IncrementalUtf8Decoder(tok)
        self._state = "thinking" if thinking_open else "text"
        self._tool_buf: list[str] = []
        self.reasoning_tokens = 0
        self.saw_im_end = False

        self._tool_schemas: dict[str, dict[str, Any]] = {}
        for t in tools or []:
            norm = _normalize_tool_spec(t)
            fn = norm.get("function", {})
            if fn.get("name"):
                self._tool_schemas[str(fn["name"])] = fn.get("parameters") or {}

    def push_token(self, tid: int) -> list[StreamEvent]:
        events: list[StreamEvent] = []
        if tid in (self._tok.id_im_end, self._tok.id_endoftext):
            self.saw_im_end = True
            events.extend(self.finish())
            return events

        if tid == self._tok.id_think_start:
            self._flush_decoder(events)
            self._state = "thinking"
            return events

        if tid == self._tok.id_think_end:
            self._flush_decoder(events)
            if self._state == "thinking":
                self._state = "text"
            return events

        if tid == self._tok.id_tool_call_start:
            self._flush_decoder(events)
            self._state = "tool_call"
            self._tool_buf.clear()
            return events

        if tid == self._tok.id_tool_call_end:
            tail = self._dec.flush()
            if tail:
                self._tool_buf.append(tail)
            if self._state == "tool_call":
                body = "".join(self._tool_buf)
                self._tool_buf.clear()
                self._state = "text"
                parsed = parse_tool_call_body(body, self._tool_schemas)
                if parsed:
                    for tc in parsed:
                        events.append(StreamEvent(kind="tool_call", tool_call=tc))
                elif body.strip():
                    events.append(StreamEvent(kind="text_delta", text=body))
            return events

        if self._state == "thinking":
            self.reasoning_tokens += 1

        chunk = self._dec.push(tid)
        if chunk:
            self._route_text(chunk, events)
        return events

    def _flush_decoder(self, events: list[StreamEvent]) -> None:
        tail = self._dec.flush()
        if tail:
            self._route_text(tail, events)

    def _route_text(self, chunk: str, events: list[StreamEvent]) -> None:
        if self._state == "thinking":
            events.append(StreamEvent(kind="reasoning_delta", text=chunk))
        elif self._state == "text":
            events.append(StreamEvent(kind="text_delta", text=chunk))
        elif self._state == "tool_call":
            self._tool_buf.append(chunk)

    def finish(self) -> list[StreamEvent]:
        events: list[StreamEvent] = []
        self._flush_decoder(events)
        if self._state == "tool_call" and self._tool_buf:
            body = "".join(self._tool_buf)
            self._tool_buf.clear()
            self._state = "text"
            parsed = parse_tool_call_body(body, self._tool_schemas)
            if parsed:
                for tc in parsed:
                    events.append(StreamEvent(kind="tool_call", tool_call=tc))
            else:
                events.append(StreamEvent(kind="text_delta", text=body))
        return events
