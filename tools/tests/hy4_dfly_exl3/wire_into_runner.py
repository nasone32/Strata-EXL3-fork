"""tools/tests/hy4_dfly_exl3/wire_into_runner.py - the four edits that let the native runner's --draft
take the DFly2 drafter's second weight source (src/program/hy4.cpp).  A REPORT, not a patcher.

The drafter side is done (hy4_dfly.hpp): Drafter::load_auto() takes the BF16 sidecar shard or the
EXL3 checkpoint directory, and describe() gives the startup line.  The runner needs four edits:

  1. Model::load_drafter()        load() -> load_auto(), and the startup line from describe()
  2. --help                      the --draft paragraph
  3. main(), the EXL3 path       drop the refusal that makes --draft a GGUF-path option
  4. nothing else: spec_round() gathers the committed latent rows and the anchor hidden exactly
     as before (the LayerKV and TargetIO contracts did not change), so one run is
         strata-hy4 <model> --draft <sidecar.safetensors | checkpoint-dir> --spec-block 4
     with the checkpoint's own directory as --draft to draft from its bundled DFly2 tensors.

This script never edits a source file.  With no --out it only reports, for the hy4.cpp it is given,
whether each anchor is found exactly once (after a rewrite of that file the anchors may be gone:
the four edits above are then the specification, not the text).  With --out it writes a patched
COPY to that path, which must lie outside the repository's src/, for a scratch build.

    python tools/tests/hy4_dfly_exl3/wire_into_runner.py src/program/hy4.cpp
    python tools/tests/hy4_dfly_exl3/wire_into_runner.py src/program/hy4.cpp --out /tmp/.../hy4.cpp
"""
from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

EDITS = [
    ("Model::load_drafter(): one entry point for both weight sources",
     "    if (!drafter->load(path, err)) return false;\n",
     "    if (!drafter->load_auto(path, err)) return false;  // a sidecar file, or an EXL3 checkpoint directory\n"),
    ("Model::load_drafter(): the startup line names the source and its byte counts",
     '    std::cerr << "Hy4 DFly2: sidecar " << drafter_->weight_bytes() << " bytes, block "\n'
     '              << drafter_->block() << " (" << drafter_->block() - 1 << " drafts per round)\\n";\n',
     '    std::cerr << "Hy4 DFly2: " << drafter_->describe() << ", block "\n'
     '              << drafter_->block() << " (" << drafter_->block() - 1 << " drafts per round)\\n";\n'),
    ("--help: the --draft paragraph",
     '                         "Speculative decoding (opt-in): --draft SIDECAR runs the official DFly2 drafter\\n"\n'
     '                         "              (model-00148-of-00148.safetensors) with --spec-block N (2..8);\\n"\n',
     '                         "Speculative decoding (opt-in): --draft PATH runs the official DFly2 drafter from the\\n"\n'
     '                         "              BF16 sidecar shard (model-00148-of-00148.safetensors) or from the DFly2\\n"\n'
     '                         "              tensors bundled in an EXL3 checkpoint DIRECTORY (its own path), with\\n"\n'
     '                         "              --spec-block N (2..8);\\n"\n'),
    ("main(): --draft is no longer a GGUF-path-only option",
     '            require(placement.draft.empty(), "--draft is a GGUF-path option (the EXL3 checkpoint has no DFly2 sidecar loader)");\n',
     '            // --draft accepts the checkpoint directory itself: its bundled DFly2 tensors are\n'
     '            // reconstructed once on the host (hy4_dfly.hpp, load_exl3).\n'),
]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("source", type=Path, help="src/program/hy4.cpp")
    ap.add_argument("--out", type=Path, help="also write a patched COPY here (outside the repository's src/)")
    ap.add_argument("--check", action="store_true", help="only report whether every anchor is found once (the default)")
    args = ap.parse_args()
    source = args.source.resolve()
    text = source.read_text()
    print(f"{source}: sha256 {hashlib.sha256(text.encode()).hexdigest()[:16]}")
    ok = True
    for label, old, _new in EDITS:
        n = text.count(old)
        print(f"  {'ok  ' if n == 1 else 'MISSING' if n == 0 else 'AMBIGUOUS'}  {label} ({n} match{'es' if n != 1 else ''})")
        ok &= n == 1
    if not ok or args.out is None:
        return 0 if ok else 1
    out = args.out.resolve()
    inside = False
    for forbidden in (source.parent, source.parents[1]):  # src/program and src
        try:
            out.relative_to(forbidden)
            inside = True
        except ValueError:
            pass
    if inside or out == source:
        print("refused: --out must be a scratch path outside the repository's src/ (this script never edits a source file)")
        return 2
    for _label, old, new in EDITS:
        text = text.replace(old, new)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text)
    print(f"patched copy written to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
