"""tools/_paths.py - where the tools find llama.cpp's gguf-py (for the MTP packer and the fixtures).

Order: $STRATA_GGUF_PY, then <engine>/third_party/llama.cpp/gguf-py (what setup.py clones), then the development
tree's ../../.ref/llama.cpp/gguf-py.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

ENGINE = Path(__file__).resolve().parents[1]


def gguf_py() -> str:
    cands = [os.environ.get("STRATA_GGUF_PY"), ENGINE / "third_party" / "llama.cpp" / "gguf-py"]
    # Also discover llama.cpp fetched by CMake (`_deps/strata_llamacpp-src/gguf-py`) or passed via `-DSTRATA_GGML_DIR`
    for bdir in sorted(ENGINE.glob("build*")):
        if not bdir.is_dir():
            continue
        cands.append(bdir / "_deps" / "strata_llamacpp-src" / "gguf-py")
        cache_file = bdir / "CMakeCache.txt"
        if cache_file.is_file():
            try:
                for line in cache_file.read_text(encoding="utf-8", errors="ignore").splitlines():
                    if line.startswith("STRATA_GGML_DIR:"):
                        val = line.split("=", 1)[1].strip()
                        if val:
                            p = Path(val)
                            cands.append((p.parent if p.name == "ggml" else p) / "gguf-py")
            except OSError:
                pass
    cands.append(ENGINE.parents[min(1, len(ENGINE.parents) - 1)] / ".ref" / "llama.cpp" / "gguf-py")   # the dev tree; a shallow install (G:\Strata) has no grandparent
    for c in cands:
        if c and (Path(c) / "gguf").is_dir():
            return str(c)
    sys.exit("llama.cpp's gguf-py was not found: build the CMake strata target first (which fetches llama.cpp "
             "into build-hip-exl3/_deps/strata_llamacpp-src/gguf-py), or set STRATA_GGUF_PY=/path/to/llama.cpp/gguf-py")


def add_gguf_py() -> None:
    p = gguf_py()
    if p not in sys.path:
        sys.path.insert(0, p)
