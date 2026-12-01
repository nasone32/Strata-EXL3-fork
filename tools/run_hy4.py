#!/usr/bin/env python3
"""Text/chat CLI for the native, experimental strata-hy4 runner."""
from __future__ import annotations

import argparse
import codecs
import json
import os
from pathlib import Path
import subprocess
import sys

import regex

from gguf_reader import GGUFFile
from strata_tokenizer import Tokenizer


class Hy4Split:
    """The three isolated splits from Tencent's Hy4 Flash tokenizer.json, in order."""

    patterns = tuple(map(regex.compile, (
        r"\p{N}{1,3}",
        r"[一-龥぀-ゟ゠-ヿ]+",
        r"""[!"#$%&'()*+,\-./:;<=>?@\[\]\\^_`{|}~][A-Za-z]+|[^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+| ?[\p{P}\p{S}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+""",
    )))

    @classmethod
    def findall(cls, text):
        parts = [text] if text else []
        for pattern in cls.patterns:
            split = []
            for part in parts:
                at = 0
                for m in pattern.finditer(part):
                    if m.start() > at:
                        split.append(part[at:m.start()])
                    split.append(m.group())
                    at = m.end()
                if at < len(part):
                    split.append(part[at:])
            parts = split
        return parts


def load_tokenizer(metadata):
    if (metadata.get("general.architecture"), metadata.get("tokenizer.ggml.model"),
            metadata.get("tokenizer.ggml.pre")) != ("hy_v4_flash", "gpt2", "hy_v4"):
        raise ValueError("expected the Hy4 Flash GGUF tokenizer")
    tk = Tokenizer(metadata["tokenizer.ggml.tokens"], metadata["tokenizer.ggml.merges"],
                   metadata["tokenizer.ggml.token_type"], pre="hy_v4")
    tk._re = Hy4Split
    return tk


# ggml token types, as the GGUF's tokenizer.ggml.token_type numbers them.
NORMAL, CONTROL, USER_DEFINED, UNUSED = 1, 3, 4, 5

# The third split as the hy4-flash-exl3 checkpoint's tokenizer.json spells it: the same class as
# Hy4Split's with `\\` written before `\]`.  Its CR and LF are the characters themselves, where Hy4Split
# and this string write the escapes; they are spelled as escapes before the comparison, and nothing else is.
CHECKPOINT_SPLIT = r"""[!"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~][A-Za-z]+|[^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+| ?[\p{P}\p{S}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"""
# What tokenizer.json may declare for each of the three splits, compared as the exact string.  A class
# written another way can mean another thing: `[぀-龥゠-ヿ一ゟ-]` has the members of `[一-龥぀-ゟ゠-ヿ]` and
# matches a different set.  So nothing is reordered or normalized beyond the newlines, and a spelling
# that is not listed here is refused.
HY4_SPLITS = ((Hy4Split.patterns[0].pattern,), (Hy4Split.patterns[1].pattern,),
              (Hy4Split.patterns[2].pattern, CHECKPOINT_SPLIT))
_CRLF = {"\r": "\\r", "\n": "\\n"}


def _escape_newlines(pattern):
    """A regex with a literal CR or LF written as the `\\r` or `\\n` escape: the same character to match.
    An escape (`\\` first) is taken as written, so an escaped newline cannot come to look like a listed one."""
    out, i = [], 0
    while i < len(pattern):
        if pattern[i] == "\\":
            out.append(pattern[i:i + 2])
            i += 2
        else:
            out.append(_CRLF.get(pattern[i], pattern[i]))
            i += 1
    return "".join(out)


def _steps(component, key):
    """The steps of a tokenizer.json Sequence, or the component alone."""
    if not component:
        return []
    return (component.get(key) or []) if component.get("type") == "Sequence" else [component]


def _json(directory, name, required=False):
    """One JSON object of a model directory: {} when it is optional and absent."""
    path = directory / name
    if not path.is_file():
        if required:
            raise ValueError(f"{directory} is not a Hy4 Flash EXL3 directory: {name} is missing")
        return {}
    try:
        with path.open(encoding="utf-8-sig") as fh:
            data = json.load(fh)
    except json.JSONDecodeError as e:
        raise ValueError(f"{path} is not valid JSON: {e}") from None
    if not isinstance(data, dict):
        raise ValueError(f"{path} is not a JSON object")
    return data


def _is_split(step, known):
    """One of Hy4Split's steps as tokenizer.json declares it: that regex in one of its listed spellings."""
    pattern = step.get("pattern") if isinstance(step, dict) else None
    declared = pattern.get("Regex") if isinstance(pattern, dict) else None
    return (step.get("type") == "Split" and step.get("behavior") == "Isolated" and not step.get("invert")
            and isinstance(declared, str) and _escape_newlines(declared) in known)


def _eos_id(sources, pieces, named):
    """The one EOS id that every source agrees on. An eos_token_id is an id or a list of them, an
    eos_token a token (or {"content": ...}), and all of them have to name a token tokenizer.json has."""
    eos = set()
    for name, value in sources:
        for v in value if isinstance(value, list) else [value]:
            if isinstance(v, dict):
                v = v.get("content")
            if isinstance(v, str):                             # tokenizer_config.json names the token
                if v not in pieces:
                    raise ValueError(f"{name}'s eos_token {v!r} is not in tokenizer.json")
                v = pieces[v]
            if v is not None and not (type(v) is int and 0 <= v < len(named) and named[v]):
                raise ValueError(f"{name}'s EOS token {v!r} is not a token tokenizer.json defines")
            if v is not None:
                eos.add(v)
    if len(eos) != 1:
        raise ValueError("expected one EOS token id that config.json, generation_config.json and "
                         f"tokenizer_config.json agree on, got {sorted(eos)}")
    return eos.pop()


def exl3_metadata(directory) -> dict:
    """An EXL3 model directory as the tokenizer metadata a GGUF shard carries, for `load_tokenizer`.

    tokenizer.json gives the vocabulary, the merges and the added tokens (special -> CONTROL, the others
    USER_DEFINED, as tools/exl3/tokenizer_to_pack.py maps them) and has to declare the pre-tokenizer
    Hy4Split is, each regex in one of its listed spellings, then ByteLevel with add_prefix_space and
    use_regex false.  The EOS id is read from config.json (top level, else text_config),
    generation_config.json and tokenizer_config.json, which have to agree on one id.  The chat template
    is chat_template.jinja, else the one embedded in tokenizer_config.json.  Whatever else in these files
    would change the ids and this wrapper does not carry is refused here, not discovered as a bad answer.
    """
    directory = Path(directory)
    config = _json(directory, "config.json", required=True)
    text = config.get("text_config") or {}
    if "hy_v4_flash" not in (config.get("model_type"), text.get("model_type")):
        raise ValueError("expected the Hy4 Flash EXL3 directory (config.json model_type hy_v4_flash), got %r"
                         % (config.get("model_type"),))
    tj = _json(directory, "tokenizer.json", required=True)
    model = tj.get("model") or {}
    if model.get("type") != "BPE":
        raise ValueError("expected a byte-level BPE tokenizer.json (model.type 'BPE'), got %r"
                         % (model.get("type"),))
    for key in ("unk_token", "dropout", "continuing_subword_prefix", "end_of_word_suffix", "fuse_unk",
                "byte_fallback", "ignore_merges"):
        if model.get(key):
            raise ValueError(f"tokenizer.json's BPE sets {key}, which this wrapper does not carry")
    steps = _steps(tj.get("pre_tokenizer"), "pretokenizers")
    if not all(map(_is_split, steps[:3], HY4_SPLITS)):
        raise ValueError("tokenizer.json's pre_tokenizer does not declare the Hy4 Flash split (three isolated "
                         "regexes, each in a known spelling)")
    byte_level = steps[3] if len(steps) == 4 else {}
    if not (isinstance(byte_level, dict) and byte_level.get("type") == "ByteLevel"
            and byte_level.get("add_prefix_space") is False and byte_level.get("use_regex") is False):
        raise ValueError("tokenizer.json's pre_tokenizer has to be the three splits followed by one ByteLevel "
                         "step with add_prefix_space and use_regex set to false")
    normalizer = tj.get("normalizer") or {}
    if normalizer.get("type") not in (None, "Sequence") or _steps(normalizer, "normalizers"):
        raise ValueError(f"tokenizer.json declares a normalizer this wrapper does not carry: {normalizer}")
    if (tj.get("post_processor") or {}).get("type") not in (None, "ByteLevel"):
        raise ValueError("tokenizer.json's post_processor is not ByteLevel: it would add tokens this wrapper "
                         "does not emit")

    vocab, added = model.get("vocab") or {}, tj.get("added_tokens") or []
    for a in added:
        if not isinstance(a, dict) or not isinstance(a.get("content"), str) or a.get("id") is None:
            raise ValueError(f"tokenizer.json has an added token without an id or a content: {a!r}")
        flags = [k for k in ("single_word", "lstrip", "rstrip", "normalized") if a.get(k)]
        if flags:
            raise ValueError(f"added token {a['content']!r} sets {', '.join(flags)}, which this wrapper does "
                             "not carry")
    ids = list(vocab.values()) + [a["id"] for a in added]
    if any(not isinstance(i, int) or i < 0 for i in ids):
        raise ValueError("tokenizer.json has a negative or non-integer token id")
    size = max([text.get("vocab_size") or config.get("vocab_size") or 0] + [i + 1 for i in ids])
    tokens, types, named, pieces = [""] * size, [UNUSED] * size, bytearray(size), {}
    for piece, i in vocab.items():
        tokens[i], types[i], named[i], pieces[piece] = piece, NORMAL, 1, i
    for a in added:
        tokens[a["id"]], types[a["id"]], named[a["id"]], pieces[a["content"]] = (
            a["content"], CONTROL if a.get("special") else USER_DEFINED, 1, a["id"])
    for i in range(size):    # embedding rows the tokenizer does not name: never matched, never emitted
        if not named[i]:
            tokens[i] = "<|reserved_%d|>" % i

    tconfig = _json(directory, "tokenizer_config.json")
    eos = _eos_id((("config.json", config.get("eos_token_id") if config.get("eos_token_id") is not None
                    else text.get("eos_token_id")),
                   ("generation_config.json", _json(directory, "generation_config.json").get("eos_token_id")),
                   ("tokenizer_config.json", tconfig.get("eos_token"))), pieces, named)
    template = directory / "chat_template.jinja"
    chat_template = template.read_text(encoding="utf-8-sig") if template.is_file() else tconfig.get("chat_template")
    if chat_template is not None and not isinstance(chat_template, str):
        raise ValueError("there is no chat_template.jinja and tokenizer_config.json's chat_template is not "
                         "a string")
    metadata = {
        "general.architecture": "hy_v4_flash",
        "tokenizer.ggml.model": "gpt2",
        "tokenizer.ggml.pre": "hy_v4",
        "tokenizer.ggml.tokens": tokens,
        "tokenizer.ggml.merges": [" ".join(m) if isinstance(m, list) else m for m in model.get("merges") or []],
        "tokenizer.ggml.token_type": types,
        "tokenizer.ggml.eos_token_id": eos,
    }
    if chat_template is not None:
        metadata["tokenizer.chat_template"] = chat_template
    return metadata


def _cache_slots(value: str) -> int | str:
    if value == "auto":
        return value
    try:
        n = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected a non-negative integer or 'auto', got {value!r}") from None
    if n < 0:
        raise argparse.ArgumentTypeError(f"expected a non-negative integer or 'auto', got {value!r}")
    return n


def _spec_block(value: str) -> int | str:
    if value == "auto":
        return value
    try:
        n = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected an integer in 2..8 or 'auto', got {value!r}") from None
    if not (2 <= n <= 8):
        raise argparse.ArgumentTypeError(f"expected an integer in 2..8 or 'auto', got {value!r}")
    return n


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path, help="first Hy4 Flash GGUF shard, or its EXL3 model directory")
    p.add_argument("prompt")
    p.add_argument("--engine", required=True, type=Path)
    p.add_argument("--gpu", type=int, help="HIP device ordinal after HIP_VISIBLE_DEVICES filtering")
    p.add_argument("--peer", type=int, help="peer HIP device ordinal")
    p.add_argument("--peer-p2p", choices=("off", "auto", "on"), help="PCIe BAR1 P2P decode mode (default: auto)")
    p.add_argument("--enable-p2p", dest="peer_p2p", action="store_const", const="auto",
                   help="alias for --peer-p2p auto")
    p.add_argument("--expert-cache", type=_cache_slots, help="hot experts per layer on the main GPU, or 'auto'")
    p.add_argument("--peer-cache", type=_cache_slots, help="next-ranked experts per layer on the peer GPU, or 'auto'")
    p.add_argument("--vram-reserve-mib", type=int,
                   help="EXL3 directory: free VRAM in MiB to keep on the main GPU")
    p.add_argument("--peer-reserve-mib", type=int,
                   help="EXL3 directory: free VRAM in MiB to keep on the peer GPU")
    p.add_argument("--warm-experts", action="store_true", help="fault all routed experts into system RAM before generation")
    p.add_argument("--require-warm-experts", action="store_true", help="also fail if the entire arena isn't initially resident")
    p.add_argument("--expert-profile", type=Path)
    p.add_argument("--record-routes", type=Path)
    p.add_argument("--verify-experts", action="store_true", help="check cached GPU results against the CPU (slow)")
    p.add_argument("--fast-experts", action="store_true", help="use Strata's grouped Q8_1 GPU experts")
    p.add_argument("--fast-prefill", action="store_true", help="use grouped GPU experts only on batched prompt tokens")
    p.add_argument("--split-host", action="store_true", help="split sparse CPU expert work by output rows")
    p.add_argument("--bundle-attn", action="store_true",
                   help="one GPU round trip for the shared-input Q/KV/gate projections (bitwise)")
    p.add_argument("--bundle-moe", action="store_true",
                   help="one round trip for latent+router; the F32 router runs on the GPU (small drift)")
    p.add_argument("--fused-ffn", action="store_true",
                   help="GPU-resident shared-FFN chain: gate|up, device SwiGLU+Q8_0 quantizer, down")
    p.add_argument("--profile-buckets", action="store_true",
                   help="print non-overlapping wall buckets for prefill and decode")
    p.add_argument("--exl3-cpu", action="store_true",
                   help="EXL3 directory: without --gpu, accept the slow scalar CPU reference (minutes a token)")
    p.add_argument("--expert-ram-mib", type=int,
                   help="EXL3 directory: MiB of host RAM for a banded copy of hot experts "
                        "(default 0: read as stored; must be >= 0)")
    p.add_argument("--expert-arena", action="store_true",
                   help="EXL3 directory: stage every routed expert in owned RAM (about 52 GiB)")
    p.add_argument("--no-expert-arena", action="store_true",
                   help="EXL3 directory: keep routed experts file-backed instead of staging the 52 GiB RAM arena")
    p.add_argument("--expert-arena-keep-pages", action="store_true",
                   help="with --expert-arena: keep the staged tensors' file pages cached as well")
    p.add_argument("--expert-adapt", action="store_true",
                   help="with --expert-arena and GPU expert cache slots (--expert-cache N and/or --peer P "
                        "--peer-cache M): let the caches fill and replace from the arena at run time; with "
                        "--draft, a verify window sees one placement and only its committed rows are fed "
                        "to it (not the placement serial decode would pass through)")
    p.add_argument("--no-expert-adapt", action="store_true",
                   help="keep the initial GPU expert cache placement static when --expert-arena is enabled")
    p.add_argument("--adapt-log", type=Path,
                   help="with --expert-adapt: journal every cache fill and replacement to FILE")
    p.add_argument("--draft", type=Path,
                   help="opt-in DFly2 speculative decoding from the official BF16 sidecar file "
                        "(model-00148-of-00148.safetensors) or from the EXL3 checkpoint directory that "
                        "bundles the drafter")
    p.add_argument("--spec-block", type=_spec_block,
                   help="draft block width including the anchor (2..8, or 'auto'; default 4)")
    p.add_argument("--spec-threads", type=int, help="drafter OpenMP threads (default: engine threads)")
    p.add_argument("--threads", type=int, default=16)
    p.add_argument("--prefill-batch", type=int, default=2048)
    p.add_argument("--kv", choices=("fp16", "q8_0"),
                   help="GPU EXL3 KV storage: fp16 (default) or rotated Q8_0")
    p.add_argument("--generate", type=int, default=32)
    p.add_argument("--raw", action="store_true", help="use the prompt verbatim, not as a chat message")
    p.add_argument("--reasoning-effort", choices=("no_think", "high", "max"), default="high")
    p.add_argument("--show-ids", action="store_true", help="print prompt token IDs to stderr")
    args = p.parse_args()
    if args.kv == "q8_0" and (args.gpu is None or not args.model.is_dir()):
        p.error("--kv q8_0 requires a Hy4 EXL3 model directory and --gpu")
    metadata = exl3_metadata(args.model) if args.model.is_dir() else GGUFFile(args.model).metadata
    tk = load_tokenizer(metadata)
    text = args.prompt
    if not args.raw:
        from jinja2 import StrictUndefined
        from jinja2.sandbox import ImmutableSandboxedEnvironment

        jinja = ImmutableSandboxedEnvironment(undefined=StrictUndefined, trim_blocks=True, lstrip_blocks=True)
        text = jinja.from_string(metadata["tokenizer.chat_template"]).render(
            messages=[{"role": "user", "content": text}], add_generation_prompt=True, tools=None,
            reasoning_effort=args.reasoning_effort,
        )
    ids = tk.encode(text, parse_special=not args.raw)
    if args.show_ids:
        print("Prompt IDs:", *ids, file=sys.stderr)
    command = [str(args.engine.resolve()), str(args.model), "--tokens", "-",
               "--threads", str(args.threads), "--generate", str(args.generate),
               "--prefill-batch", str(args.prefill_batch)]
    if args.gpu is not None:
        command += ["--gpu", str(args.gpu)]
    for name in ("peer", "expert_cache", "peer_cache", "vram_reserve_mib", "peer_reserve_mib",
                 "expert_profile", "record_routes", "draft",
                  "spec_block", "spec_threads", "expert_ram_mib", "adapt_log", "kv", "peer_p2p"):
        if (value := getattr(args, name)) is not None:
            command += ["--" + name.replace("_", "-"), str(value)]
    for name in ("warm_experts", "require_warm_experts", "verify_experts", "fast_experts", "fast_prefill",
                 "split_host", "bundle_attn", "bundle_moe", "fused_ffn", "profile_buckets", "exl3_cpu",
                 "expert_arena", "no_expert_arena", "expert_arena_keep_pages", "expert_adapt", "no_expert_adapt"):
        if getattr(args, name):
            command += ["--" + name.replace("_", "-")]
    env = os.environ.copy()
    env.setdefault("OMP_PROC_BIND", "close")
    env.setdefault("OMP_PLACES", "cores")
    decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
    special = set(tk.special_tokens.values())
    with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, env=env) as child:
        child.stdin.write(" ".join(map(str, ids)))
        child.stdin.close()
        for line in child.stdout:
            token = int(line)
            if token == metadata["tokenizer.ggml.eos_token_id"]:
                continue
            if token in special:
                print(decoder.decode(b"", final=True) + tk.tokens[token], end="", flush=True)
                decoder.reset()
            else:
                print(decoder.decode(tk.token_bytes(token)), end="", flush=True)
        print(decoder.decode(b"", final=True))
        return child.wait()


if __name__ == "__main__":
    raise SystemExit(main())
