"""tools/hy4_exl3_tokenizer.py - the Hy4 Flash EXL3 checkpoint's tokenizer, for tools/run_hy4.py.

An EXL3 checkpoint is a directory, not a GGUF. Its tokenizer is Hugging Face's tokenizer.json (a
byte-level BPE vocabulary, its merges and the added tokens) and its chat template is the
chat_template.jinja beside it.  run_hy4.py reads all of that from GGUF metadata, so this module
builds the same metadata dictionary from the directory and the chat CLI, the template and the
streaming decoder run unchanged.

The vocabulary is the BPE vocab by id, then the added tokens by id.  A BPE token has GGUF token type
1; an added token has 3 (CONTROL) when tokenizer.json marks it special and 4 (USER_DEFINED)
otherwise.  That is the split llama.cpp's GGUF conversion makes and tools/strata_tokenizer.py
reads: type 3 is matched only with parse_special, type 4 always.  On the Tencent checkpoint the
lists come out identical to the split GGUF's (tools/test_hy4_exl3.py compares them when the GGUF is
on the machine).
"""
from __future__ import annotations

import json
import pathlib


def is_checkpoint(path) -> bool:
    """A directory holding the text model's config and the safetensors index."""
    path = pathlib.Path(path)
    return (path.is_dir() and (path / "config.json").is_file()
            and (path / "model.safetensors.index.json").is_file())


def _pairs(merges) -> list[str]:
    out = []
    for merge in merges:
        if isinstance(merge, str):
            out.append(merge)
            continue
        if isinstance(merge, list) and len(merge) == 2 and all(isinstance(part, str) for part in merge):
            out.append(" ".join(merge))
            continue
        raise ValueError("tokenizer.json: a merge that is neither 'a b' nor ['a', 'b']: %r" % (merge,))
    return out


def checkpoint_metadata(path) -> dict:
    """The GGUF-metadata dictionary run_hy4.py reads, built from the checkpoint directory."""
    path = pathlib.Path(path)
    with open(path / "tokenizer.json", encoding="utf-8") as handle:
        tokenizer = json.load(handle)
    model = tokenizer["model"]
    if model.get("type") != "BPE":
        raise ValueError("expected a byte-level BPE tokenizer.json, got model type %r" % (model.get("type"),))
    vocab = model["vocab"]
    added = tokenizer.get("added_tokens") or []
    size = max([int(i) for i in vocab.values()] + [int(a["id"]) for a in added]) + 1
    tokens: list[str | None] = [None] * size
    types: list[int] = [1] * size
    for token, ident in vocab.items():
        ident = int(ident)
        if ident < 0 or ident >= size or tokens[ident] is not None:
            raise ValueError("tokenizer.json: vocabulary id %d is out of range or repeated" % ident)
        tokens[ident] = token
    for entry in added:
        ident = int(entry["id"])
        if ident < 0 or ident >= size or tokens[ident] is not None:
            raise ValueError("tokenizer.json: added token id %d is out of range or already in the vocabulary" % ident)
        tokens[ident] = entry["content"]
        types[ident] = 3 if entry.get("special") else 4
    if any(token is None for token in tokens):
        raise ValueError("tokenizer.json: the vocabulary and the added tokens do not cover every id")
    with open(path / "chat_template.jinja", encoding="utf-8") as handle:
        template = handle.read()
    with open(path / "config.json", encoding="utf-8") as handle:
        config = json.load(handle)
    text = config.get("text_config", {})
    if config.get("model_type") != "hy_v4_flash":
        raise ValueError("expected a hy_v4_flash checkpoint, got model_type %r" % (config.get("model_type"),))
    return {
        "general.architecture": "hy_v4_flash",
        "tokenizer.ggml.model": "gpt2",
        "tokenizer.ggml.pre": "hy_v4",
        "tokenizer.ggml.tokens": tokens,
        "tokenizer.ggml.merges": _pairs(model["merges"]),
        "tokenizer.ggml.token_type": types,
        "tokenizer.ggml.eos_token_id": int(text["eos_token_id"]),
        "tokenizer.chat_template": template,
    }
