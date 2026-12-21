"""Tekken v15 (n4-v6) tokenizer for Mistral 5 consolidated checkpoints (tekken.json)."""
from __future__ import annotations

import base64
import json
import re
from pathlib import Path
from typing import Any, Sequence

try:
    import regex as _regex_mod
except ImportError:
    _regex_mod = None


_REQUIRED_SPECIAL_TOKENS = (
    "<unk>", "<s>", "</s>", "<pad>", "[THINK]", "[/THINK]", "[TOOL_CALLS]", "[ARGS]",
)


def _bpe_merge_bytes(piece: bytes, ranks: dict[bytes, int]) -> list[int]:
    if not piece:
        return []
    direct = ranks.get(piece)
    if direct is not None:
        return [direct]
    parts = [piece[i:i + 1] for i in range(len(piece))]
    while len(parts) > 1:
        best_rank = None
        best_idx = -1
        for i in range(len(parts) - 1):
            merged = parts[i] + parts[i + 1]
            r = ranks.get(merged)
            if r is not None and (best_rank is None or r < best_rank):
                best_rank = r
                best_idx = i
        if best_idx < 0:
            break
        parts[best_idx:best_idx + 2] = [parts[best_idx] + parts[best_idx + 1]]
    out: list[int] = []
    for p in parts:
        r = ranks.get(p)
        if r is not None:
            out.append(r)
        else:
            for b in p:
                out.append(ranks[bytes([b])])
    return out


class TekkenTokenizer:
    def __init__(self, data: dict[str, Any]):
        if not isinstance(data, dict) or not isinstance(data.get("config"), dict):
            raise ValueError("missing Tekken configuration")
        cfg = data["config"]
        self.version = cfg.get("version")
        self.num_special_tokens = cfg.get("default_num_special_tokens")
        self.vocab_size = cfg.get("default_vocab_size")
        specials = data.get("special_tokens")
        vocab = data.get("vocab")
        if (self.version != "v15" or type(self.num_special_tokens) is not int
                or type(self.vocab_size) is not int or self.num_special_tokens < 0
                or not isinstance(specials, list) or not isinstance(vocab, list)
                or len(specials) > self.num_special_tokens
                or self.vocab_size > len(vocab) + self.num_special_tokens):
            raise ValueError("invalid Tekken v15 vocabulary sizes")
        inner_vocab_size = self.vocab_size - self.num_special_tokens
        if inner_vocab_size < 256:
            raise ValueError("Tekken v15 needs a complete 256-byte vocabulary")
        pattern = cfg.get("pattern")
        if not isinstance(pattern, str) or not pattern:
            raise ValueError("missing Tekken pattern")
        if _regex_mod is None:
            raise ImportError("Tekken v15 requires the regex package")
        self._pattern = _regex_mod.compile(pattern)

        defined_specials: dict[int, dict[str, Any]] = {}
        defined_tokens: set[str] = set()
        for entry in specials:
            if not isinstance(entry, dict):
                raise ValueError("invalid special token")
            rank = entry.get("rank")
            token = entry.get("token_str")
            if (type(rank) is not int or not 0 <= rank < len(specials) or rank in defined_specials
                    or not isinstance(token, str) or not token or token in defined_tokens
                    or type(entry.get("is_control")) is not bool):
                raise ValueError("invalid, non-contiguous, or duplicate special token")
            defined_specials[rank] = entry
            defined_tokens.add(token)

        self.special_id_to_str: dict[int, str] = {}
        self.special_str_to_id: dict[str, int] = {}
        self.control_ids: set[int] = set()
        self.control_tokens: list[str] = []
        for rank in range(self.num_special_tokens):
            entry = defined_specials.get(rank) or {
                "rank": rank, "token_str": f"<SPECIAL_{rank}>", "is_control": True,
            }
            token = entry["token_str"]
            if token in self.special_str_to_id:
                raise ValueError("invalid or duplicate special token filler")
            self.special_id_to_str[rank] = token
            self.special_str_to_id[token] = rank
            if entry["is_control"]:
                self.control_ids.add(rank)
                self.control_tokens.append(token)

        vocab = vocab[:inner_vocab_size]
        self.bytes_to_rank: dict[bytes, int] = {}
        self.rank_to_bytes: list[bytes] = [b""] * inner_vocab_size
        for rank, entry in enumerate(vocab):
            if not isinstance(entry, dict) or not isinstance(entry.get("token_bytes"), str):
                raise ValueError("invalid vocabulary token")
            try:
                raw = base64.b64decode(entry["token_bytes"], validate=True)
            except (ValueError, TypeError) as e:
                raise ValueError("invalid vocabulary token base64") from e
            if (entry.get("rank") != rank or type(entry.get("rank")) is not int
                    or not raw or raw in self.bytes_to_rank
                    or (rank < 256 and raw != bytes([rank]))):
                raise ValueError("invalid, non-contiguous, or duplicate vocabulary token")
            self.rank_to_bytes[rank] = raw
            self.bytes_to_rank[raw] = rank
        if any(bytes([b]) not in self.bytes_to_rank for b in range(256)):
            raise ValueError("incomplete byte vocabulary")

        self.model_settings_builder = data.get("model_settings_builder")
        self.reasoning_effort_values: tuple[str, ...] | None = None
        self.default_reasoning_effort: str | None = None
        if self.model_settings_builder is not None:
            if not isinstance(self.model_settings_builder, dict):
                raise ValueError("invalid model_settings_builder")
            reasoning = self.model_settings_builder.get("reasoning_effort")
            if reasoning is not None:
                if not isinstance(reasoning, dict) or reasoning.get("type", "enum") != "enum":
                    raise ValueError("invalid reasoning_effort model settings builder")
                values = reasoning.get("values")
                default = reasoning.get("default")
                accepts_none = reasoning.get("accepts_none", True)
                if (not isinstance(values, list) or not values
                        or any(not isinstance(v, str) or not v for v in values)
                        or len(set(values)) != len(values) or accepts_none is not True
                        or not isinstance(default, str) or default not in values):
                    raise ValueError("invalid reasoning_effort model settings builder")
                self.reasoning_effort_values = tuple(values)
                self.default_reasoning_effort = default

        def required(token: str) -> int:
            rank = self.special_str_to_id.get(token)
            if rank is None or self.special_id_to_str.get(rank) != token:
                raise ValueError(f"missing required special token {token!r}")
            return rank

        required_ids = {token: required(token) for token in _REQUIRED_SPECIAL_TOKENS}
        self.unk_token_id = required_ids["<unk>"]
        self.bos_token_id = required_ids["<s>"]
        self.eos_token_id = required_ids["</s>"]
        self.pad_token_id = required_ids["<pad>"]
        self.think_open_id = required_ids["[THINK]"]
        self.think_close_id = required_ids["[/THINK]"]
        self.tool_calls_id = required_ids["[TOOL_CALLS]"]
        self.args_id = required_ids["[ARGS]"]
        self._special_tokens = dict(self.special_str_to_id)
        for alias, rank in (("<think>", self.think_open_id), ("</think>", self.think_close_id)):
            if alias in self._special_tokens and self._special_tokens[alias] != rank:
                raise ValueError(f"conflicting special token alias {alias!r}")
            self._special_tokens[alias] = rank
        self.special_tokens = self._special_tokens
        self._special_re = self._compile_specials(self._special_tokens)
        always = {s for s, rank in self.special_str_to_id.items() if rank not in self.control_ids}
        always.update(("<think>", "</think>"))
        self._always_re = self._compile_specials(always)
        self._bpe_cache: dict[bytes, tuple[int, ...]] = {}
        self.token_types = [3 if i in self.control_ids else 4 for i in range(self.num_special_tokens)]
        self.is_mistral5 = True
        self.tokens = [self.token_bytes(i).decode("latin1") for i in range(self.vocab_size)]

    @staticmethod
    def _compile_specials(tokens: Any) -> re.Pattern[str] | None:
        tokens = list(tokens)
        if not tokens:
            return None
        return re.compile("|".join(re.escape(s) for s in sorted(tokens, key=len, reverse=True)))

    @classmethod
    def from_file(cls, path: str | Path) -> "TekkenTokenizer":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(data)

    @classmethod
    def from_dir(cls, model_dir: str | Path) -> "TekkenTokenizer":
        return cls.from_file(Path(model_dir) / "tekken.json")

    def resolve_reasoning_effort(self, value: str | None = None) -> str:
        """Resolve an omitted effort and reject values the checkpoint does not declare."""
        if self.reasoning_effort_values is None or self.default_reasoning_effort is None:
            raise ValueError("reasoning_effort is not supported by this checkpoint")
        if value is None or value == "":
            value = self.default_reasoning_effort
        if not isinstance(value, str) or value not in self.reasoning_effort_values:
            raise ValueError(f"unsupported reasoning_effort {value!r}; expected one of "
                             f"{', '.join(self.reasoning_effort_values)}")
        return value

    def _encode_plain(self, text: str) -> list[int]:
        if not text:
            return []
        out: list[int] = []
        offset = self.num_special_tokens
        end = 0
        for match in self._pattern.finditer(text):
            if match.start() != end or match.end() <= end:
                raise ValueError("Tekken pattern skipped text")
            end = match.end()
            piece = match.group(0).encode("utf-8")
            cached = self._bpe_cache.get(piece)
            if cached is None:
                merged = tuple(offset + r for r in _bpe_merge_bytes(piece, self.bytes_to_rank))
                if len(self._bpe_cache) < 65536:
                    self._bpe_cache[piece] = merged
                cached = merged
            out.extend(cached)
        if end != len(text):
            raise ValueError("Tekken pattern skipped text")
        return out

    def _encode_matching(self, text: str, pat: re.Pattern[str] | None, plain=()) -> list[int]:
        if pat is None:
            return self._encode_plain(text)
        spans = sorted(plain) if plain else []
        out: list[int] = []
        pos = 0
        si = 0
        plain_end = 0
        for m in pat.finditer(text):
            start = m.start()
            while si < len(spans) and spans[si][0] <= start:
                plain_end = max(plain_end, spans[si][1])
                si += 1
            if start < plain_end:
                continue
            if start > pos:
                out.extend(self._encode_plain(text[pos:start]))
            out.append(self._special_tokens[m.group(0)])
            pos = m.end()
        if pos < len(text):
            out.extend(self._encode_plain(text[pos:]))
        return out

    def encode(self, text: str, parse_special: bool = False, plain=()) -> list[int]:
        if not text:
            return []
        pat = self._special_re if parse_special else self._always_re
        return self._encode_matching(text, pat, plain)

    def token_bytes(self, token_id: int) -> bytes:
        tid = int(token_id)
        if not 0 <= tid < self.vocab_size:
            raise ValueError(f"Token ID must be in [0, {self.vocab_size}), got {tid}")
        if tid < self.num_special_tokens:
            token = self.special_id_to_str[tid]
            if token == "[THINK]":
                return b""
            if token == "[/THINK]":
                return b"</think>"
            if tid in self.control_ids and token not in ("[TOOL_CALLS]", "[ARGS]"):
                return b""
            return token.encode("utf-8")
        return self.rank_to_bytes[tid - self.num_special_tokens]

    def decode(self, token_ids: Sequence[int], skip_special_tokens: bool = True) -> str:
        buf = bytearray()
        for tid_raw in token_ids:
            tid = int(tid_raw)
            if tid < self.num_special_tokens and skip_special_tokens and tid in self.control_ids:
                continue
            buf.extend(self.token_bytes(tid))
        return buf.decode("utf-8", errors="replace")
