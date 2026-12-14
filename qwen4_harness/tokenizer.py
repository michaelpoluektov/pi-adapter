"""Qwen4 BPE tokenizer wrapper.

Uses HuggingFace `tokenizers` (Rust) when installed (default in the Nix package),
with an exact pure-Python GPT-2 byte-level BPE fallback so the harness and tests
can run in minimal Python environments without native wheels.
"""
from __future__ import annotations

import json
import re
import unicodedata
from functools import lru_cache
from pathlib import Path
from typing import Iterable


def _bytes_to_unicode() -> dict[int, str]:
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, (chr(c) for c in cs)))


_B2U = _bytes_to_unicode()
_U2B = {v: k for k, v in _B2U.items()}


def _is_letter(ch: str) -> bool:
    return unicodedata.category(ch)[0] == "L"


def _is_mark(ch: str) -> bool:
    return unicodedata.category(ch)[0] == "M"


def _is_number(ch: str) -> bool:
    return unicodedata.category(ch)[0] == "N"


def _is_letter_or_mark(ch: str) -> bool:
    c = unicodedata.category(ch)[0]
    return c == "L" or c == "M"


def _is_letter_or_number(ch: str) -> bool:
    c = unicodedata.category(ch)[0]
    return c == "L" or c == "N"


_CONTRACTIONS = re.compile(r"(?i:'s|'t|'re|'ve|'m|'ll|'d)")


def _qwen4_pretokenize(text: str) -> list[str]:
    r"""Exact stdlib equivalent of Qwen4's PCRE pre-tokenizer regex:
    (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
    """
    out: list[str] = []
    n = len(text)
    i = 0
    while i < n:
        ch = text[i]

        # 1. Contractions: (?i:'s|'t|'re|'ve|'m|'ll|'d)
        if ch == "'":
            m = _CONTRACTIONS.match(text, i)
            if m:
                out.append(m.group(0))
                i = m.end()
                continue

        # 2. [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+
        if _is_letter_or_mark(ch):
            j = i + 1
            while j < n and _is_letter_or_mark(text[j]):
                j += 1
            out.append(text[i:j])
            i = j
            continue
        if (
            ch not in ("\r", "\n")
            and not _is_letter_or_number(ch)
            and i + 1 < n
            and _is_letter_or_mark(text[i + 1])
        ):
            j = i + 2
            while j < n and _is_letter_or_mark(text[j]):
                j += 1
            out.append(text[i:j])
            i = j
            continue

        # 3. \p{N} (single digit/number codepoint)
        if _is_number(ch):
            out.append(ch)
            i += 1
            continue

        # 4.  ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*
        def _is_punct_other(c: str) -> bool:
            return (not c.isspace()) and (not _is_letter_or_mark(c)) and (not _is_number(c))

        if _is_punct_other(ch) or (ch == " " and i + 1 < n and _is_punct_other(text[i + 1])):
            j = i + (1 if ch == " " else 0)
            while j < n and _is_punct_other(text[j]):
                j += 1
            while j < n and text[j] in ("\r", "\n"):
                j += 1
            out.append(text[i:j])
            i = j
            continue

        # 5. \s*[\r\n]+ | \s+(?!\S) | \s+
        if ch.isspace():
            j = i
            last_nl = -1
            while j < n and text[j].isspace():
                if text[j] in ("\r", "\n"):
                    last_nl = j
                j += 1
            if last_nl >= i:
                out.append(text[i : last_nl + 1])
                i = last_nl + 1
            elif j < n and j - i > 1:
                # \s+(?!\S): leave the last space for the next token
                out.append(text[i : j - 1])
                i = j - 1
            else:
                out.append(text[i:j])
                i = j
            continue

        out.append(ch)
        i += 1
    return out


class _FallbackBpeTokenizer:
    """Exact pure-Python BPE tokenizer loading HuggingFace `tokenizer.json`."""

    def __init__(self, path: Path) -> None:
        raw = json.loads(path.read_text(encoding="utf-8"))
        model = raw["model"]
        self.vocab: dict[str, int] = dict(model["vocab"])
        self.id_to_token: dict[int, str] = {v: k for k, v in self.vocab.items()}
        self.special_tokens: dict[str, int] = {}
        self.non_special_added: dict[str, int] = {}
        for item in raw.get("added_tokens", []):
            tok_id = int(item["id"])
            content = str(item["content"])
            self.id_to_token[tok_id] = content
            if item.get("special", False):
                self.special_tokens[content] = tok_id
            else:
                self.non_special_added[content] = tok_id

        self.bpe_ranks: dict[tuple[str, str], int] = {}
        for rank, merge in enumerate(model.get("merges", [])):
            if isinstance(merge, list):
                pair = (merge[0], merge[1])
            else:
                a, b = merge.split(" ", 1)
                pair = (a, b)
            self.bpe_ranks[pair] = rank

        self._bpe_cache: dict[str, list[int]] = {}
        if self.non_special_added:
            ordered = sorted(self.non_special_added.keys(), key=len, reverse=True)
            self._non_special_re = re.compile("|".join(re.escape(k) for k in ordered))
        else:
            self._non_special_re = None

    def _bpe_word(self, piece: str) -> list[int]:
        cached = self._bpe_cache.get(piece)
        if cached is not None:
            return cached
        byte_str = "".join(_B2U[b] for b in piece.encode("utf-8"))
        word = list(byte_str)
        if len(word) <= 1:
            ids = [self.vocab[w] for w in word]
            self._bpe_cache[piece] = ids
            return ids

        ranks = self.bpe_ranks
        while len(word) > 1:
            best_rank = 10**12
            best_pair: tuple[str, str] | None = None
            for idx in range(len(word) - 1):
                p = (word[idx], word[idx + 1])
                r = ranks.get(p)
                if r is not None and r < best_rank:
                    best_rank = r
                    best_pair = p
            if best_pair is None:
                break
            a, b = best_pair
            merged: list[str] = []
            idx = 0
            wlen = len(word)
            while idx < wlen:
                if idx + 1 < wlen and word[idx] == a and word[idx + 1] == b:
                    merged.append(a + b)
                    idx += 2
                else:
                    merged.append(word[idx])
                    idx += 1
            word = merged

        ids = [self.vocab[w] for w in word]
        if len(self._bpe_cache) < 200_000:
            self._bpe_cache[piece] = ids
        return ids

    def encode_ordinary(self, text: str) -> list[int]:
        """Encode plain data text with special tokens disabled (anti-injection)."""
        if not text:
            return []
        ids: list[int] = []
        if self._non_special_re is None:
            for piece in _qwen4_pretokenize(text):
                ids.extend(self._bpe_word(piece))
            return ids

        pos = 0
        for m in self._non_special_re.finditer(text):
            if m.start() > pos:
                for piece in _qwen4_pretokenize(text[pos : m.start()]):
                    ids.extend(self._bpe_word(piece))
            ids.append(self.non_special_added[m.group(0)])
            pos = m.end()
        if pos < len(text):
            for piece in _qwen4_pretokenize(text[pos:]):
                ids.extend(self._bpe_word(piece))
        return ids

    def token_to_id(self, tok: str) -> int | None:
        if tok in self.special_tokens:
            return self.special_tokens[tok]
        if tok in self.non_special_added:
            return self.non_special_added[tok]
        return self.vocab.get(tok)

    def decode_bytes(self, ids: Iterable[int], skip_special: bool = False) -> bytes:
        special_ids = set(self.special_tokens.values()) if skip_special else set()
        buf = bytearray()
        for tid in ids:
            if tid in special_ids:
                continue
            s = self.id_to_token.get(tid)
            if s is None:
                continue
            if tid in self.special_tokens.values() or tid in self.non_special_added.values():
                buf.extend(s.encode("utf-8"))
            else:
                for ch in s:
                    b = _U2B.get(ch)
                    if b is not None:
                        buf.append(b)
                    else:
                        buf.extend(ch.encode("utf-8"))
        return bytes(buf)


class Qwen4Tokenizer:
    """Unified Qwen4 tokenizer supporting fast HF `tokenizers` + pure-Python fallback."""

    def __init__(self, tokenizer_json: str | Path, force_fallback: bool = False) -> None:
        self.path = Path(tokenizer_json)
        self._hf = None
        self._fb: _FallbackBpeTokenizer | None = None
        self._special_id_to_str: dict[int, str] = {}
        self._special_str_to_id: dict[str, int] = {}

        raw_added = json.loads(self.path.read_text(encoding="utf-8")).get("added_tokens", [])
        for item in raw_added:
            tid = int(item["id"])
            content = str(item["content"])
            if item.get("special", False):
                self._special_id_to_str[tid] = content
                self._special_str_to_id[content] = tid

        if not force_fallback:
            try:
                from tokenizers import Tokenizer as HfTokenizer  # type: ignore

                self._hf = HfTokenizer.from_file(str(self.path))
            except ImportError:
                self._hf = None

        if self._hf is None:
            self._fb = _FallbackBpeTokenizer(self.path)

        # Resolve required Qwen4 control token IDs
        self.id_endoftext = self.special_id("<|endoftext|>")
        self.id_im_start = self.special_id("<|im_start|>")
        self.id_im_end = self.special_id("<|im_end|>")
        self.id_vision_start = self.special_id("<|vision_start|>")
        self.id_vision_end = self.special_id("<|vision_end|>")
        self.id_image_pad = self.special_id("<|image_pad|>")
        self.id_think_start = self.special_id("<think>")
        self.id_think_end = self.special_id("</think>")
        self.id_tool_call_start = self.special_id("<tool_call>")
        self.id_tool_call_end = self.special_id("</tool_call>")

    @property
    def backend(self) -> str:
        return "hf_tokenizers" if self._hf is not None else "python_bpe"

    def special_id(self, token: str) -> int:
        tid = self._special_str_to_id.get(token)
        if tid is None:
            raise ValueError(f"Missing special token in {self.path}: {token!r}")
        return tid

    def encode_data(self, text: str) -> list[int]:
        """Encode untrusted text with special tokens disabled (anti-injection)."""
        if not text:
            return []
        if self._hf is not None:
            # HF tokenizers still matches `special=True` added_tokens even with
            # add_special_tokens=False unless split/stripped; to guarantee
            # allow_special=False semantics (chat_template.jinja lines 8-11),
            # escape/split on special tokens only if present.
            if any(st in text for st in self._special_str_to_id):
                return self._encode_data_safe_hf(text)
            return list(self._hf.encode(text, add_special_tokens=False).ids)
        assert self._fb is not None
        return self._fb.encode_ordinary(text)

    def _encode_data_safe_hf(self, text: str) -> list[int]:
        assert self._hf is not None
        # Split special strings into single characters so HF never emits a control ID.
        ordered = sorted(self._special_str_to_id.keys(), key=len, reverse=True)
        pat = re.compile("|".join(re.escape(k) for k in ordered))
        ids: list[int] = []
        pos = 0
        for m in pat.finditer(text):
            if m.start() > pos:
                ids.extend(self._hf.encode(text[pos : m.start()], add_special_tokens=False).ids)
            tok_txt = m.group(0)
            # Split at first character so it cannot match the added special token
            ids.extend(self._hf.encode(tok_txt[:1], add_special_tokens=False).ids)
            if len(tok_txt) > 1:
                ids.extend(self._hf.encode(tok_txt[1:], add_special_tokens=False).ids)
            pos = m.end()
        if pos < len(text):
            ids.extend(self._hf.encode(text[pos:], add_special_tokens=False).ids)
        return ids

    def decode(self, ids: Iterable[int], skip_special_tokens: bool = False) -> str:
        id_list = list(ids)
        if not id_list:
            return ""
        if self._hf is not None:
            return self._hf.decode(id_list, skip_special_tokens=skip_special_tokens)
        assert self._fb is not None
        return self._fb.decode_bytes(id_list, skip_special=skip_special_tokens).decode("utf-8", errors="replace")


class IncrementalUtf8Decoder:
    """Streams token IDs into valid UTF-8 chunks without breaking multi-byte sequences."""

    def __init__(self, tok: Qwen4Tokenizer) -> None:
        self._tok = tok
        self._pending_ids: list[int] = []
        self._emitted_text = ""

    def push(self, tid: int) -> str:
        self._pending_ids.append(tid)
        decoded = self._tok.decode(self._pending_ids, skip_special_tokens=False)
        # Hold back incomplete UTF-8 replacement tail until more bytes arrive.
        if decoded.endswith("\ufffd") and len(self._pending_ids) < 8:
            return ""
        delta = decoded[len(self._emitted_text) :]
        self._emitted_text = decoded
        # Periodically compact prefix once cleanly synced on a boundary
        if len(self._pending_ids) >= 64 and not decoded.endswith("\ufffd"):
            self._pending_ids.clear()
            self._emitted_text = ""
        return delta

    def flush(self) -> str:
        if not self._pending_ids:
            return ""
        decoded = self._tok.decode(self._pending_ids, skip_special_tokens=False)
        delta = decoded[len(self._emitted_text) :]
        self._pending_ids.clear()
        self._emitted_text = ""
        return delta
