#!/usr/bin/env python3
"""Smoke-test helper: tokenize a prompt with the pack tokenizer, print comma-separated ids.

The prompts are chosen to be naturally well-posed - each ends where the continuation is pinned (a
function header to complete, a fact sheet's next line, mid-list records) - and each was MEASURED
run-to-run reproducible on the target's greedy path (5/5 identical outputs at 48-128 tokens) before
being used: the smoke's identity checks need a reproducible reference.  Chat-template framing and
free-form questions were measured NOT reproducible on this build (the greedy path walks near-tied
special tokens) and are avoided on purpose.
"""
import argparse
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "tools"))
import strata_tokenizer as ST  # noqa: E402

PROMPTS = {
    # a CODE task with a pinned continuation (the function header is the last line): the greedy path
    # is well-posed, and this prompt measured reproducible run to run on the target (5/5 identical)
    "code": ("Write a Python function binary_search(arr, target) that returns the index of target "
             "in a sorted array or -1 when it is absent. Include a short docstring and two asserts.\n\n"
             "def binary_search(arr, target):\n"),
    # a PROSE task with a pinned continuation (a fact sheet whose next line is fixed by the pattern):
    # also measured reproducible run to run (5/5 identical).  Free-form questions ("What is the
    # capital of France?") and chat-template framing were measured NOT reproducible on this target -
    # the greedy path walks near-tied special tokens - so the well-posed form is what the smoke uses.
    "prose": ("A short geography fact sheet, one country per line.\n"
              "France: the capital is Paris and the river through Paris is the Seine.\n"
              "Italy: the capital is Rome and the river through Rome is the Tiber.\n"
              "Japan: the capital is"),
    # a > 2048-token context of varied, definite records (the conversation-cache parity tool's shape),
    # ending exactly at the next record's number so the continuation is pinned by the list's pattern
    "long": ("Remember this list of records.\n" +
             "\n".join(f"Record {i}: blue square, green triangle, red circle." for i in range(190)) +
             "\nRecord 190:"),
}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("kind", choices=list(PROMPTS))
    ap.add_argument("--tokenizer", required=True)
    a = ap.parse_args()
    p = pathlib.Path(a.tokenizer)
    vocab = json.loads((p / "vocab.json").read_text())
    tokens = [None] * len(vocab)
    for t, i in vocab.items():
        tokens[i] = t
    tk = ST.Tokenizer(tokens, (p / "merges.txt").read_text().split("\n"),
                      json.loads((p / "token_type.json").read_text()))
    ids = tk.encode(PROMPTS[a.kind])
    assert ids and all(0 <= i < len(vocab) for i in ids), "tokenization produced invalid ids"
    print(",".join(str(i) for i in ids))

if __name__ == "__main__":
    main()
