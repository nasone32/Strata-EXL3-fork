"""ROCm HIP kernels for the packed EXL3 vision linears, compiled once into the user's cache dir.

`vision_hip.hip` holds the procedural tile unpack and the two fused Hadamard transforms.  On first use the source is
compiled with `amdclang++ -x hip -shared -fPIC -O3 --offload-arch=<gcnArchName>` into
`$XDG_CACHE_HOME/strata/vision_hip_<arch>_<sha256[:12]>.so` (about 1 s) and loaded with ctypes.  The build goes to a
temporary file that is renamed into place, so several encoders starting at once cannot read a half-written library,
and the result is linked against the libamdhip64 this process already has mapped (the PyTorch ROCm one).  Every entry
point is a plain C function taking device pointers and the current PyTorch stream.

Without a HIP compiler, on a CPU-only PyTorch, or with `STRATA_VISION_HIP=0`, `load()` returns None and
`vision_gpu.PackedVisionOps` keeps its pure-PyTorch path; the output is the same up to float rounding.
"""
from __future__ import annotations

import ctypes
import hashlib
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np

try:                                                   # imported as a package (tools on sys.path) ...
    from .codebook import codebook_lut
except ImportError:                                    # ... or as a script from inside tools/exl3
    import os
    import sys
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from exl3.codebook import codebook_lut                            # noqa: E402

SOURCE = Path(__file__).with_name("vision_hip.hip")
COMPILERS = ("/opt/rocm/bin/amdclang++", "/usr/bin/amdclang++", "amdclang++", "/opt/rocm/bin/hipcc", "hipcc")
_CACHE = {}                                            # arch -> kernels (or None: not usable)


def _cache_dir() -> Path:
    return Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "strata"


def _compiler() -> str | None:
    for name in COMPILERS:
        if os.sep in name:
            if os.access(name, os.X_OK):
                return name
        elif subprocess.run(["which", name], capture_output=True).returncode == 0:
            return name
    return None


def _runtime_lib() -> str | None:
    """The libamdhip64 mapped into this process: the kernel library must share the HIP runtime of PyTorch."""
    with open("/proc/self/maps", encoding="utf-8") as maps:
        for line in maps:
            path = line.rsplit(None, 1)[-1]
            if "libamdhip64.so" in path and path.startswith("/"):
                return path
    return None


def _bind(lib, name, restype, *argtypes):
    fn = getattr(lib, name)
    fn.restype, fn.argtypes = restype, list(argtypes)
    return fn


def _load(arch: str, device: str = "cuda:0"):
    """Compile (if needed) and load the kernel library for `arch`; None when it cannot be built or verified."""
    if arch in _CACHE:
        return _CACHE[arch]
    lib = None
    try:
        compiler, runtime = _compiler(), _runtime_lib()
        if compiler is None or runtime is None:
            raise OSError("no HIP compiler or no libamdhip64 in this process")
        source = SOURCE.read_bytes()
        digest = hashlib.sha256(source + compiler.encode() + b"v1").hexdigest()[:12]
        target = _cache_dir() / f"vision_hip_{arch}_{digest}.so"
        if not target.is_file():
            target.parent.mkdir(parents=True, exist_ok=True)
            fd, temp = tempfile.mkstemp(prefix="vision_hip_", suffix=".so.tmp", dir=target.parent)
            os.close(fd)
            try:
                # -l:<soname> picks the runtime PyTorch already loaded (one HIP runtime per process)
                command = [compiler, "-x", "hip", "--offload-arch=" + arch, "-shared", "-fPIC", "-O3",
                           "-o", temp, str(SOURCE),
                           "-L" + str(Path(runtime).parent), "-l:" + Path(runtime).name,
                           "-Wl,-rpath," + str(Path(runtime).parent)]
                built = subprocess.run(command, capture_output=True, text=True, timeout=180)
                if built.returncode:
                    raise OSError("HIP build failed: " + " ".join(built.stderr.splitlines()[-3:])[:300])
                os.replace(temp, target)               # atomic: concurrent encoders see only a complete file
            finally:
                if os.path.exists(temp):
                    os.unlink(temp)
        lib = _open(target, device)
    except (OSError, AttributeError, ValueError, subprocess.SubprocessError) as exc:
        if os.environ.get("STRATA_VISION_HIP_DEBUG"):
            print("vision HIP kernels unavailable: %s" % exc, flush=True)
        lib = None
    _CACHE[arch] = lib
    return lib


def _open(target: Path, device: str = "cuda:0"):
    """Load the library and prove its three codebooks bit-exact against the numpy reference."""
    lib = ctypes.CDLL(str(target))
    k = type("Kernels", (), {})()
    k.codebook = _bind(lib, "vh_codebook", ctypes.c_int, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p)
    # pointers first, then plain ints: the callers pass tensor.data_ptr() and the stream handle as Python ints
    k.unpack = _bind(lib, "vh_unpack", ctypes.c_int,
                     *([ctypes.c_void_p] * 2 + [ctypes.c_int] * 8 + [ctypes.c_void_p]))
    k.had_in = _bind(lib, "vh_had_in", ctypes.c_int,
                     *([ctypes.c_void_p] * 3 + [ctypes.c_int] * 4 + [ctypes.c_void_p]))
    k.had_out = _bind(lib, "vh_had_out", ctypes.c_int,
                      *([ctypes.c_void_p] * 4 + [ctypes.c_int] * 6 + [ctypes.c_void_p]))
    import torch
    lut = torch.empty(65536, dtype=torch.int16, device=device)
    stream = ctypes.c_void_p(torch.cuda.current_stream(device).cuda_stream)
    for cb in range(3):
        if k.codebook(lut.data_ptr(), cb, stream):
            raise OSError("codebook kernel launch failed")
        if not np.array_equal(lut.cpu().numpy().view(np.uint16), codebook_lut(cb).view(np.uint16)):
            raise OSError("codebook %d is not bit-exact" % cb)
    return k


def load(arch: str, device: str = "cuda:0"):
    """The kernels for `arch` (e.g. "gfx1100"), or None when the pure-PyTorch path has to be used."""
    return _load(arch, device)
