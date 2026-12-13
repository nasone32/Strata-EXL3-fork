#!/usr/bin/env python3
"""Portable EXL3 server entry point. No machine-specific model paths or presets."""
import argparse
import ctypes
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

import strata_experts as experts

ROOT = Path(__file__).resolve().parents[1]


def _is_qwen4_moe(model_dir: Path) -> bool:
    try:
        cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
        return cfg.get("model_type") == "qwen4_moe"
    except Exception:
        return False


def _default_engine_bin(qwen4_moe: bool = False) -> str:
    env = os.environ.get("STRATA_EXL3_ENGINE")
    if env:
        return env
    rels = (("build-qwen4-exl3-hip/strata", "build-hip-exl3/strata", "build-qwen-exl3-hip/strata", "build/strata")
            if qwen4_moe else
            ("build-hip-exl3/strata", "build-qwen-exl3-hip/strata", "build/strata"))
    suffix = ".exe" if os.name == "nt" else ""
    for rel in rels:
        cand = ROOT / (rel + suffix)
        if cand.is_file() and os.access(cand, os.X_OK):
            return str(cand)
    return str(ROOT / (rels[0] + suffix))


def _default_rocm_lib_dirs() -> list[str]:
    explicit = os.environ.get("STRATA_ROCM_LIB")
    if explicit:
        return [d for d in explicit.split(os.pathsep) if d and os.path.isdir(d)]
    if os.name == "nt":
        root = os.environ.get("ROCM_PATH") or os.environ.get("HIP_PATH")
        return [str(Path(root) / "bin")] if root and (Path(root) / "bin").is_dir() else []
    out = []
    for d in ("/opt/rocm/lib", "/opt/rocm/lib/llvm/lib"):
        if os.path.isdir(d):
            out.append(d)
    return out


_RDNA3_FAMILY = ("gfx1100", "gfx1101", "gfx1102")
_RDNA4_FAMILY = ("gfx1201", "gfx1200")


def _arch_family(arch: str) -> tuple[str, ...]:
    if arch in _RDNA3_FAMILY:
        return _RDNA3_FAMILY
    if arch in _RDNA4_FAMILY:
        return _RDNA4_FAMILY
    return (arch,)


def _arch_candidates(arch: str) -> list[str]:
    fam = _arch_family(arch)
    return [arch] + [a for a in fam if a != arch]


def _remap_visible_devices(items: list[str], env_val: str | None) -> list[str]:
    if not env_val:
        return items
    parts = [x.strip() for x in env_val.split(",") if x.strip()]
    if not parts:
        return items
    try:
        indices = [int(x) for x in parts]
    except ValueError:
        return items
    return [items[i] for i in indices if 0 <= i < len(items)]


def _kfd_gpu_arches(sysfs: str | Path = "/sys") -> list[str]:
    base = Path(sysfs) / "class" / "kfd" / "kfd" / "topology" / "nodes"
    if not base.is_dir():
        return []
    try:
        nodes = sorted((p for p in base.iterdir() if p.name.isdigit()), key=lambda p: int(p.name))
    except OSError:
        return []
    found: list[str] = []
    for node in nodes:
        try:
            props: dict[str, str] = {}
            for line in (node / "properties").read_text(encoding="utf-8", errors="ignore").splitlines():
                k, _, v = line.partition(" ")
                if k:
                    props[k] = v.strip()
            simd = int(props.get("simd_count") or 0)
            ver = int(props.get("gfx_target_version") or 0)
            if simd <= 0 or ver <= 0:
                continue
        except (OSError, ValueError):
            continue
        found.append(f"gfx{ver // 10000}{(ver // 100) % 100:x}{ver % 100:x}")
    return found


def _rocminfo_gpu_arches() -> list[str]:
    rocminfo = os.environ.get("STRATA_EXPERTS_ROCMINFO") or shutil.which("rocminfo") or "/opt/rocm/bin/rocminfo"
    if not (rocminfo and os.path.isfile(rocminfo) and os.access(rocminfo, os.X_OK)):
        return []
    try:
        out = subprocess.run([rocminfo], capture_output=True, text=True, timeout=15).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    agents: list[str] = []
    cur_gpu = False
    cur_name: str | None = None
    for raw in out.splitlines():
        line = raw.strip()
        if line.startswith("Agent "):
            if cur_gpu and cur_name:
                agents.append(cur_name)
            cur_gpu = False
            cur_name = None
        elif line.startswith("Device Type:"):
            cur_gpu = line.endswith("GPU")
        elif line.startswith("Name:") and cur_name is None:
            cur_name = line.split(":", 1)[1].strip().split(":", 1)[0]
    if cur_gpu and cur_name:
        agents.append(cur_name)
    return [a for a in agents if a.startswith("gfx")]


def _parse_engine_device_listing(text: str) -> list[str]:
    """The gfx names in `strata-device --list-devices` output, in the runtime's device order."""
    return re.findall(r"^\s*arch\s+(gfx[0-9a-f]+)\b", text, flags=re.MULTILINE)


def _engine_gpu_arches(engine_bin: str | None = None) -> list[str]:
    """Windows: ask the built engine (`strata-device --list-devices`), which reports one `arch gfx...` line per GPU.

    KFD sysfs and rocminfo do not exist there.  The runtime has already applied HIP_VISIBLE_DEVICES, so the
    list is in the engine's own order.  Unlike the other two sources this creates a GPU context for a moment.
    """
    if os.name != "nt":
        return []
    if engine_bin:
        probes = [Path(engine_bin).expanduser().with_name("strata-device.exe")]
    else:
        probes = [ROOT / rel / "strata-device.exe" for rel in
                  ("build-qwen4-exl3-hip", "build-hip-exl3", "build-qwen-exl3-hip", "build")]
    for probe in probes:
        if not probe.is_file():
            continue
        try:
            out = subprocess.run([str(probe), "--list-devices"], capture_output=True, text=True, timeout=30).stdout
        except (OSError, subprocess.SubprocessError):
            continue
        arches = _parse_engine_device_listing(out)
        if arches:
            return arches
    return []


def detect_hip_arch(gpu_ordinal: int = 0, *, sysfs: str | Path = "/sys", engine_bin: str | None = None) -> str | None:
    """Detect the gfx arch name (e.g. gfx1100) of HIP ordinal `gpu_ordinal` without creating a GPU context
    (Windows, with neither sysfs nor rocminfo: from the built engine's device listing)."""
    if gpu_ordinal < 0:
        return None
    arches = _kfd_gpu_arches(sysfs)
    if arches:
        arches = _remap_visible_devices(arches, os.environ.get("ROCR_VISIBLE_DEVICES"))
        arches = _remap_visible_devices(arches, os.environ.get("HIP_VISIBLE_DEVICES"))
    else:
        arches = _rocminfo_gpu_arches()
        # rocminfo already applies ROCR_VISIBLE_DEVICES internally, not HIP_VISIBLE_DEVICES.
        arches = _remap_visible_devices(arches, os.environ.get("HIP_VISIBLE_DEVICES"))
        if not arches:
            arches = _engine_gpu_arches(engine_bin)
    if 0 <= gpu_ordinal < len(arches):
        return arches[gpu_ordinal]
    return None


def _parse_hipblaslt_version_header(path: Path) -> int | None:
    try:
        text = path.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return None
    m_maj = re.search(r"#define\s+HIPBLASLT_VERSION_MAJOR\s+(\d+)", text)
    m_min = re.search(r"#define\s+HIPBLASLT_VERSION_MINOR\s+(\d+)", text)
    m_pat = re.search(r"#define\s+HIPBLASLT_VERSION_PATCH\s+(\d+)", text)
    if not (m_maj and m_min and m_pat):
        return None
    return int(m_maj.group(1)) * 100000 + int(m_min.group(1)) * 100 + int(m_pat.group(1))


def _hipblaslt_search_lib_dirs() -> list[Path]:
    if os.name == "nt":
        return [Path(d) for d in _default_rocm_lib_dirs()]
    raw_dirs: list[str] = []
    for var in ("STRATA_ROCM_LIB", "LD_LIBRARY_PATH"):
        val = os.environ.get(var, "")
        if val:
            raw_dirs.extend(d for d in val.split(":") if d)
    rocm_path = os.environ.get("ROCM_PATH", "")
    if rocm_path:
        raw_dirs.append(str(Path(rocm_path) / "lib"))
    raw_dirs.append("/opt/rocm/lib")
    rocm_opt = Path("/opt/rocm")
    if rocm_opt.is_dir():
        for core_lib in sorted(rocm_opt.glob("core-*/lib"), reverse=True):
            raw_dirs.append(str(core_lib))
    seen: set[str] = set()
    out: list[Path] = []
    for d in raw_dirs:
        if d not in seen:
            seen.add(d)
            out.append(Path(d))
    return out


def _detect_hipblaslt_version_ctypes(lib_dirs: list[Path]) -> int | None:
    candidates: list[str] = []
    for d in lib_dirs:
        for name in ("libhipblaslt.so", "libhipblaslt.so.1"):
            p = d / name
            if p.is_file():
                candidates.append(str(p))
    candidates.extend(("libhipblaslt.so", "libhipblaslt.so.1"))
    seen: set[str] = set()
    for cand in candidates:
        if cand in seen:
            continue
        seen.add(cand)
        try:
            lib = ctypes.CDLL(cand)
            handle = ctypes.c_void_p()
            if lib.hipblasLtCreate(ctypes.byref(handle)) != 0:
                continue
            try:
                ver = ctypes.c_int(0)
                if lib.hipblasLtGetVersion(handle, ctypes.byref(ver)) == 0 and ver.value > 0:
                    return int(ver.value)
            finally:
                try:
                    lib.hipblasLtDestroy(handle)
                except Exception:
                    pass
        except (OSError, AttributeError):
            continue
    return None


def detect_hipblaslt_version(*, allow_ctypes: bool = True) -> int | None:
    """Detect the installed hipBLASLt version (MAJOR*100000 + MINOR*100 + PATCH).

    Reads hipblaslt-version.h first to avoid creating a HIP context in Python;
    falls back to ctypes libhipblaslt.so only if headers are absent.
    """
    lib_dirs = _hipblaslt_search_lib_dirs()
    checked_roots: set[Path] = set()
    for d in lib_dirs:
        roots = [d.parent]
        try:
            resolved = d.resolve()
            if resolved.parent != d.parent:
                roots.append(resolved.parent)
        except OSError:
            pass
        for root in roots:
            if root in checked_roots:
                continue
            checked_roots.add(root)
            for rel in ("include/hipblaslt/hipblaslt-version.h", "include/hipblaslt-version.h"):
                ver = _parse_hipblaslt_version_header(root / rel)
                if ver is not None:
                    return ver
    if allow_ctypes and os.name != "nt":
        return _detect_hipblaslt_version_ctypes(lib_dirs)
    return None


def _valid_tuning_table(path: Path, arch: str, ver: int) -> bool:
    if not path.is_file():
        return False
    allowed = set(_arch_family(arch))
    try:
        with path.open("r", encoding="utf-8", errors="replace") as fh:
            for raw in fh:
                line = raw.strip()
                if not line or line.startswith("#"):
                    continue
                parts = line.split()
                return (
                    len(parts) == 3
                    and parts[0] == "STRATA_HIPBLASLT_TUNING_V1"
                    and parts[1] in allowed
                    and parts[2] == str(ver)
                )
    except OSError:
        return False
    return False


def resolve_hipblaslt_tuning(a, gpu_ids: list[int]) -> str | None:
    """Resolve STRATA_HIPBLASLT_TUNING for Qwen/MiMo EXL3 launches.

    Returns:
      - resolved table path string when enabled and found
      - "" when explicitly disabled (`off`/`0`/`none`) while an inherited env var is set
      - None when unset / not found
    """
    raw = getattr(a, "hipblaslt_tuning", None)
    if raw is None:
        raw = os.environ.get("STRATA_HIPBLASLT_TUNING") or "auto"
    mode = str(raw).strip()
    low = mode.lower()
    if low in ("off", "0", "none"):
        return "" if os.environ.get("STRATA_HIPBLASLT_TUNING") else None
    if low != "auto":
        path = Path(mode).expanduser()
        if not path.is_file():
            raise experts.Refused(f"--hipblaslt-tuning file not found: {path}")
        return str(path.resolve())
    inherited = os.environ.get("STRATA_HIPBLASLT_TUNING", "").strip()
    if inherited and inherited.lower() not in ("auto", "off", "0", "none"):
        return inherited
    if not gpu_ids:
        return None
    arch = detect_hip_arch(gpu_ids[0], engine_bin=getattr(a, "engine_bin", None))
    ver = detect_hipblaslt_version()
    if not arch or not ver:
        return None
    xdg = os.environ.get("XDG_CACHE_HOME")
    if xdg:
        cache_base: Path | None = Path(xdg).expanduser()
    else:
        try:
            cache_base = Path.home() / ".cache"
        except RuntimeError:
            cache_base = None
    search_dirs: list[Path] = []
    if cache_base is not None:
        search_dirs.append(cache_base / "strata" / "hipblaslt")
    search_dirs.append(ROOT / "tools" / "hip")
    cand_arches = _arch_candidates(arch)
    for directory in search_dirs:
        for cand_arch in cand_arches:
            table = directory / f"{cand_arch}-hipblaslt-{ver}.txt"
            if _valid_tuning_table(table, arch, ver):
                return str(table.resolve())
    return None


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--family", choices=("qwen", "mimo"), default="qwen")
    p.add_argument("--model-dir", default=os.environ.get("STRATA_EXL3_MODEL"),
                   help="local EXL3 directory (or STRATA_EXL3_MODEL)")
    p.add_argument("--tokenizer", default=os.environ.get("STRATA_EXL3_TOKENIZER"),
                   help="converted tokenizer directory; otherwise detected in the model")
    p.add_argument("--engine-bin", default=None)
    p.add_argument("--engine-log", type=Path, help="append engine diagnostics to this file")
    p.add_argument("--vision", choices=("yes", "no", "none", "cpu", "gpu", "peer"), default="no",
                   help="Qwen images: cpu, gpu (primary; same as yes), or peer (default: no)")
    p.add_argument("--vision-python", type=Path, help="Python with PyTorch for the EXL3 image encoder")
    p.add_argument("--vision-tokens", type=int, help="maximum image tokens per picture (default: 1024)")
    p.add_argument("--gpu", default=os.environ.get("STRATA_EXL3_GPUS"),
                   help="physical GPU list, default 0 (0,1 when a peer is requested)")
    p.add_argument("--peer-device", type=int, default=os.environ.get("STRATA_EXL3_PEER_DEVICE"),
                   help="peer index within the visible --gpu list; usually 1")
    p.add_argument("--peer-p2p", choices=("off", "auto", "on"), default=None,
                   help="PCIe BAR1 peer-to-peer decode mode (default: engine auto probe)")
    p.add_argument("--enable-p2p", dest="peer_p2p", action="store_const", const="auto",
                   help="alias for --peer-p2p auto")
    p.add_argument("--peer-prefill-pipe", action="store_true",
                   help="experimental 2-GPU chunk pipeline prefill (clones upper layers onto peer GPU)")
    p.add_argument("--resident", choices=("all", "peer", "0"),
                   default=os.environ.get("STRATA_EXL3_RESIDENT", "all"))
    p.add_argument("--cpu", choices=("auto", "on", "off"), default="auto",
                   help="auto: on for one-GPU Qwen and for MiMo; off for peer Qwen")
    p.add_argument("--cpu-threads", type=int, help="CPU expert workers (default at most 8)")
    p.add_argument("--aux-cpus", default=os.environ.get("STRATA_AUX_CPUS"),
                   help="auxiliary thread affinity: list, auto, or off; default unpinned")
    p.add_argument("--expert-cache", default=os.environ.get("STRATA_EXL3_EXPERT_CACHE", "auto"))
    p.add_argument("--peer-slots", type=int, default=None,
                   help="Qwen peer cap; default fills the engine's free-VRAM budget")
    p.add_argument("--max-context", type=int, help="default: Qwen 65536, MiMo 16384")
    p.add_argument("--kv", choices=("fp16", "f16", "int8", "q8_0", "q8", "q4_0", "k8v4",
                                    "manifold_2b", "manifold_3b", "manifold_4b", "manifold_5b"), default="q8_0",
                   help="Qwen KV cache storage format (default: q8_0, Hadamard-rotated 8-bit; f16/fp16 for 16-bit; "
                         "k8v4 or q4_0 for tighter VRAM; manifold_*b is ManifoldKV)")
    p.add_argument("--kv-resident", type=int, default=None,
                   help="Qwen KV streaming: resident cells per QSA layer in VRAM, full KV mirrored in RAM (e.g. 131072 for 1M fp16)")
    p.add_argument("--rope-scaling", choices=("none", "linear", "yarn"), default=None,
                   help="context extension past the trained length (e.g. yarn with --rope-scale 2 for 512k on a 256k-native model)")
    p.add_argument("--rope-scale", type=float, default=None,
                   help="rope extension factor for --rope-scaling linear/yarn (512k on 256k-native: 2)")
    p.add_argument("--memory-limit-mib", type=int, default=None,
                   help="total RAM (MiB) the engine may use; its parking/save/restore admission guard keeps its floor under it")
    p.add_argument("--conversation-cache-mib", type=int, default=None,
                   help="RAM budget (MiB) for parked conversations in the serve cache (default: engine default, parking off at 0)")
    p.add_argument("--conversation-cache-slots", type=int, default=None,
                   help="at most N parked conversations (engine default 4)")
    p.add_argument("--conversation-cache-min-free-mib", type=int, default=None,
                   help="RAM floor (MiB of MemAvailable) kept when parking/saving/restoring (engine default 2560)")
    p.add_argument("--prompt-cache", type=int, default=None,
                   help="conversation checkpoints kept between requests (engine default 6; 0 = reread every prompt)")
    p.add_argument("--kv-dc", choices=("on", "off"), default=None,
                   help="ManifoldKV block-DC mean + sign-bit gate (engine default on; off is the A/B arm)")
    p.add_argument("--kv-cs", choices=("on", "off"), default=None,
                   help="ManifoldKV Cauchy-Schwarz preconditioning (engine default off; STRATA_KV_CS=1 also turns it on)")
    p.add_argument("--qsa-indexer", type=int, default=None,
                   help="Qwen QSA sparse-attention selection budget in cells/query (default: 2048; e.g. 4096)")
    p.add_argument("--prefill", type=int, help="default: Qwen 8192, MiMo 512")
    p.add_argument("--hipblaslt-tuning", default=os.environ.get("STRATA_HIPBLASLT_TUNING") or "auto",
                   help="hipBLASLt prefill tuning table: auto (default), off, or path to a table")
    p.add_argument("--prompt-cache", type=int, default=None,
                   help="retained prompt checkpoints; omit for engine default, 0 disables")
    p.add_argument("--prompt-cache-every", type=int, default=None,
                   help="periodic checkpoint interval in prompt tokens; omit for engine default")
    p.add_argument("--qwen-16k-peer", action="store_true",
                   help="native 4.05 bpw on 2×7900 XTX: 16384-token prefill, 7200 peer slots, prompt loan")
    p.add_argument("--expert-vram", type=float, help="MiMo: primary expert budget, GiB")
    p.add_argument("--reserve", type=int, default=2048, help="primary free-VRAM reserve, MiB (vision is counted separately)")
    p.add_argument("--peer-reserve", type=int, default=4096, help="peer free-VRAM reserve, MiB (vision is counted separately)")
    p.add_argument("--expert-profile", help="optional measured expert placement profile")
    p.add_argument("--no-expert-profile", action="store_true")
    p.add_argument("--ple-file", default=os.environ.get("STRATA_EXL3_PLE_FILE"))
    p.add_argument("--ple-io", choices=("direct", "mmap", "ram"),
                   default=os.environ.get("STRATA_EXL3_PLE_IO", "direct"),
                   help="Qwen n-gram table I/O mode (default: direct; mmap uses OS page cache)")
    p.add_argument("--mtp-dir", default=os.environ.get("STRATA_EXL3_MTP_DIR"))
    p.add_argument("--no-mtp", action="store_true",
                   help="disable MTP speculative decoding even when bundled mtp.* weights or --mtp-dir exist")
    p.add_argument("--draft", choices=("mtp", "dflash2"), default="mtp",
                   help="drafter for the Qwen target: mtp (needs --mtp-dir or bundled mtp.* weights; default) "
                        "or dflash2 (the compressed-EXL3 DFlash2 drafter, needs --dflash2-dir)")
    p.add_argument("--dflash2-dir", default=os.environ.get("STRATA_EXL3_DFLASH2_DIR"),
                   help="the DFlash2 drafter's model directory (config.json + model.safetensors)")
    p.add_argument("--spec", type=int, default=None,
                   help="speculative verify window size (default: 3 on Qwen4-35B MTP, 4 on Qwen3.8 / DFlash2)")
    p.add_argument("--spec-min-p", type=float, default=0.5)
    p.add_argument("--parallel", "--slots", "--batch", dest="parallel", type=int, default=None,
                   help="concurrent request slots on Qwen (default: 1; >=2 enables batched slots + --batch-mtp)")
    p.add_argument("--batch-mtp", dest="batch_mtp", action="store_true", default=None,
                   help="verify 1 MTP draft token per slot in batched windows (default: auto on when --parallel >= 2 with MTP)")
    p.add_argument("--no-batch-mtp", dest="batch_mtp", action="store_false",
                   help="disable per-slot MTP drafting in batched windows")
    p.add_argument("--drafter", help="MiMo DFlash directory (optional)")
    p.add_argument("--experts", default=os.environ.get("STRATA_EXPERTS") or None,
                   help="(highly experimental) N (1..32): routed experts per token and layer on --family qwen to "
                        "explore higher quality at the expense of speed, e.g. --experts 16 on Qwen4-35B (default: "
                        "the model's 8); 1 GPU or main + peer. STRATA_EXPERTS=N likewise. A non-integer is the "
                        "(deprecated) legacy .strata-experts.json disk pack path")
    p.add_argument("--token-alpha", "--moe-token-alpha", dest="token_alpha", action="store_true", default=None,
                   help="(experimental) Watch Your Norms Eq. 4 Token Alpha: with --experts N, normalize routed "
                        "expert weights by the model's training-time top-k mass (k_train=8 on Qwen4-35B) instead of top-N")
    p.add_argument("--no-token-alpha", "--no-moe-token-alpha", dest="token_alpha", action="store_false",
                   help="disable MoE Token Alpha normalization")
    p.add_argument("--reasoning-effort", choices=("none", "low", "medium", "high", "xhigh"),
                   default=os.environ.get("STRATA_REASONING_EFFORT") or None,
                   help="default thinking effort for requests omitting reasoning_effort (Qwen default: xhigh)")
    p.add_argument("--temperature", type=float, default=None,
                   help="default sampling temperature for requests omitting temperature (Qwen default: 1.0; 0 = greedy)")
    p.add_argument("--top-p", type=float, default=None,
                   help="default nucleus sampling top_p (Qwen default: 0.95)")
    p.add_argument("--top-k", type=int, default=None,
                   help="default sampling top_k in 1..64 (Qwen default: 20)")
    p.add_argument("--repack-in-memory", dest="repack_in_memory", action="store_true", default=None,
                   help="permute routed experts into Band-8 in RAM at startup (auto on 1-GPU Qwen with AVX-512BW)")
    p.add_argument("--no-repack-in-memory", dest="repack_in_memory", action="store_false",
                   help="keep native tile layout in RAM instead of permuting into Band-8 (AVX-512BW) "
                        "or Avx2Swz2 (AVX2) at startup")
    p.add_argument("--port", type=int, default=8085)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--model-name", help="override the model ID advertised by the API")
    p.add_argument("--api-key", help="required when listening beyond localhost")
    p.add_argument("--open", action="store_true", help="open the browser after loading")
    p.add_argument("--dry-run", action="store_true", help="print the config; start nothing")
    return p


def validate_dflash2(a):
    """The launcher's DFlash2 gate (also the tested contract): the Qwen family only (MiMo DFlash is a
    different, unported drafter), a real drafter directory, 2 <= spec <= 8.  The Qwen expert-peer
    tier (--peer-device, a SECOND GPU of expert rows) is supported: the drafter stays on the
    primary with the shared embedding/head and the verify window."""
    if a.family != "qwen":
        raise experts.Refused(f"--draft dflash2 is the Qwen3.8-Flash-Next drafter; --family {a.family} "
                              "keeps its own drafters (MiMo: --drafter)")
    if not a.dflash2_dir:
        raise experts.Refused("--draft dflash2 needs --dflash2-dir (the drafter's model directory)")
    drafter = Path(a.dflash2_dir).expanduser()
    if not (drafter / "config.json").is_file() or not (drafter / "model.safetensors").is_file():
        raise experts.Refused(f"--dflash2-dir is not a DFlash2 drafter directory (needs config.json and "
                              f"model.safetensors): {drafter}")
    if not 2 <= a.spec <= 8:
        raise experts.Refused("--spec must be 2..8 with --draft dflash2 (the verify window's rows)")


def draft_args(a):
    """The engine's DFlash2 arguments (also the tested contract): --draft dflash2, the model directory,
    the window - and NOTHING else: no --mtp (the engine clears it anyway), no --spec-min-p (an MTP
    mechanism the DFlash2 window does not use), no draft-vocabulary file (the whole head)."""
    return ["--draft", "dflash2", "--draft-model", str(Path(a.dflash2_dir).expanduser()), "--spec", str(a.spec)]


def experts_count(a):
    """--experts is either an integer count of routed experts per token/layer (--experts 16) or the path of a
    legacy .strata-experts.json disk pack.  An integer (any sign, so `--experts 0` is a refused count, not a
    file named "0") is validated here and cleared from `a.experts`: the engine gets `--experts N` and the
    packed-expert gates in strata_experts see no descriptor."""
    if a.experts is None:
        return None
    try:
        n = int(str(a.experts).strip())
    except ValueError:
        return None   # a legacy descriptor path
    if a.family != "qwen":
        raise experts.Refused("--experts <count> is only supported on --family qwen")
    if not 1 <= n <= 32:
        raise experts.Refused("--experts count must be in 1..32")
    a.experts = None
    return n


def make_config(a):
    experts_used = experts_count(a)
    token_alpha_opt = getattr(a, "token_alpha", None)
    token_alpha_env = os.environ.get("STRATA_MOE_TOKEN_ALPHA")
    if token_alpha_opt is None:
        raw_ta = (token_alpha_env or "").strip().lower()
        if raw_ta in ("1", "true", "on", "yes"):
            token_alpha = True
        elif raw_ta in ("", "0", "false", "off", "no"):
            token_alpha = False
        else:
            raise experts.Refused(
                f"STRATA_MOE_TOKEN_ALPHA must be 1/0 (true/false/on/off/yes/no), got {token_alpha_env!r}"
            )
    else:
        token_alpha = token_alpha_opt
    if token_alpha and a.family != "qwen":
        raise experts.Refused("--token-alpha is only supported on --family qwen")
    qwen_16k_peer = getattr(a, "qwen_16k_peer", False)
    if qwen_16k_peer:
        if (a.family != "qwen" or a.peer_device is None or a.experts or a.repack_in_memory
                or os.environ.get("STRATA_QWEN_BAND8", "0") not in ("", "0")):
            raise experts.Refused("--qwen-16k-peer requires native Qwen with --peer-device")
        if a.prefill not in (None, 16384):
            raise experts.Refused("--qwen-16k-peer requires --prefill 16384; omit the profile for other chunks")
        a.prefill = 16384
        if a.peer_slots is None:
            a.peer_slots = 7200
    a.max_context = a.max_context or (16384 if a.family == "mimo" else 65536)
    a.prefill = a.prefill or (512 if a.family == "mimo" else 8192)
    if a.draft == "dflash2":
        if a.spec is None:
            a.spec = 4
        validate_dflash2(a)   # refuses --family mimo up front: the MiMo branch below never sees it
    if not a.model_dir:
        raise experts.Refused("--model-dir (or STRATA_EXL3_MODEL) is required")
    model = Path(a.model_dir).expanduser().resolve()
    if not model.is_dir():
        raise experts.Refused(f"model directory does not exist: {model}")
    qwen4_moe = _is_qwen4_moe(model)
    if a.spec is None:
        a.spec = 3 if (qwen4_moe and a.draft == "mtp") else 4
    if getattr(a, "peer_prefill_pipe", False) and (a.family != "qwen" or a.peer_device is None):
        raise experts.Refused("--peer-prefill-pipe requires --family qwen with --peer-device")
    parallel = getattr(a, "parallel", None)
    batch_mtp_opt = getattr(a, "batch_mtp", None)
    if parallel is not None and parallel < 1:
        raise experts.Refused("--parallel/--slots/--batch must be >= 1")
    if batch_mtp_opt is True and (parallel is None or parallel < 2):
        raise experts.Refused("--batch-mtp requires --parallel 2 or higher")
    if parallel is not None and parallel >= 2:
        if a.family != "qwen":
            raise experts.Refused("--parallel >= 2 is only supported on --family qwen")
        if a.resident == "peer":
            raise experts.Refused("--parallel >= 2 cannot combine with --resident peer (use default --resident all)")
        if getattr(a, "peer_prefill_pipe", False):
            raise experts.Refused("--parallel >= 2 cannot combine with --peer-prefill-pipe")
        if a.draft == "dflash2":
            raise experts.Refused("--parallel >= 2 is not supported with --draft dflash2 (use default MTP or --no-mtp)")
    if not a.engine_bin:
        a.engine_bin = _default_engine_bin(qwen4_moe=qwen4_moe)
    wmap = experts.read_weight_map(str(model))
    family, _ = experts.detect_family(str(model), wmap)
    want = "mimo_v2" if a.family == "mimo" else "qwen4exp"
    if family != want:
        raise experts.Refused(f"--family {a.family} does not match this model ({family})")
    if a.host not in ("127.0.0.1", "localhost", "::1") and not a.api_key:
        raise experts.Refused("--api-key is required with a non-local --host")
    if a.resident == "peer" and a.peer_device is None:
        raise experts.Refused("--resident peer requires --peer-device")
    if a.resident == "peer" and a.family == "qwen":
        if a.experts or a.repack_in_memory or os.environ.get("STRATA_QWEN_BAND8", "0") not in ("", "0") or \
                os.environ.get("STRATA_QWEN_AVX2_SWZ2", "0") not in ("", "0"):
            raise experts.Refused("Qwen --resident peer requires native, unrepacked experts")
        if os.environ.get("STRATA_EXL3_PEER_PREFILL", "1") == "0":
            raise experts.Refused("Qwen --resident peer requires peer prefill")
        if os.environ.get("STRATA_EXL3_CPU_HYBRID_PEER", "0") not in ("", "0"):
            raise experts.Refused("Qwen --resident peer cannot use STRATA_EXL3_CPU_HYBRID_PEER")
    if min(a.max_context, a.prefill) < 1 or min(a.reserve, a.peer_reserve) < 0:
        raise experts.Refused("context/prefill must be positive; VRAM reserves cannot be negative")
    if a.cpu_threads is not None and a.cpu_threads < 1:
        raise experts.Refused("--cpu-threads must be positive")
    if a.peer_slots is not None and not 0 <= a.peer_slots <= 65535:
        raise experts.Refused("--peer-slots must be 0..65535")
    try:
        gpus = [int(g) for g in (a.gpu or ("0,1" if a.peer_device is not None else "0")).split(",")]
    except ValueError:
        raise experts.Refused("--gpu must be a comma-separated list of device numbers")
    if not gpus or len(set(gpus)) != len(gpus) or min(gpus) < 0:
        raise experts.Refused("--gpu must list distinct, nonnegative device numbers")
    if a.peer_device is not None and not 0 < a.peer_device < len(gpus):
        raise experts.Refused("--peer-device must name a non-primary index in the visible --gpu list")
    if a.peer_device is None and len(gpus) != 1:
        raise experts.Refused("multiple GPUs need --peer-device; these launchers do not split layers")
    vision = None
    vision_mode = getattr(a, "vision", "no")
    vision_tokens = getattr(a, "vision_tokens", None)
    if vision_tokens is not None and vision_tokens < 1:
        raise experts.Refused("--vision-tokens must be positive")
    if vision_mode not in ("no", "none"):
        if a.family != "qwen":
            raise experts.Refused("--vision is only supported on Qwen EXL3")
        if vision_mode == "peer" and a.peer_device is None:
            raise experts.Refused("--vision peer requires --peer-device")
        pipe = os.environ.get("STRATA_EXL3_PF_PIPE", "0")
        if getattr(a, "peer_prefill_pipe", False) or (pipe and not pipe.startswith("0")):
            raise experts.Refused("--vision cannot combine with the peer prefill pipeline")
        if a.draft == "dflash2":
            raise experts.Refused("--vision does not support --draft dflash2")
        if not (any(name.startswith("model.visual.") for name in wmap) or
                any(path.is_file() for path in model.glob("vision*.safetensors"))):
            raise experts.Refused(f"no vision weights found in {model}")
        use_gpu = vision_mode != "cpu"
        python = (getattr(a, "vision_python", None) or Path(sys.executable)).expanduser().absolute()
        if not a.dry_run and not os.access(python, os.X_OK):
            raise experts.Refused(f"vision Python is not executable: {python}")
        vision = {"exe": str(python), "script": str(ROOT / "tools" / "exl3" / "vision.py"),
                  "model": str(model), "gpu": use_gpu}
        if use_gpu:
            vision["cuda_device"] = gpus[a.peer_device if vision_mode == "peer" else 0]
        if vision_tokens is not None:
            vision["max_tokens"] = vision_tokens
    if a.tokenizer:
        tokenizer = Path(a.tokenizer).expanduser().resolve()
    else:
        def _qwen4_tpl_current(tdir: Path) -> bool:
            if not qwen4_moe or not (model / "tokenizer.json").is_file():
                return True
            ct = tdir / "chat_template.jinja"
            if not ct.is_file():
                return False
            src = ct.read_text(encoding="utf-8", errors="ignore")
            return "<tools>" in src and "message.tool_calls" in src

        tokenizer = next(
            (t for t in (model / "tokenizer", model)
             if (t / "vocab.json").is_file() and _qwen4_tpl_current(t) and (
                 (t / "token_type.json").is_file() or not (model / "tokenizer.json").is_file())),
            None,
        )
        if tokenizer is None and (model / "tokenizer.json").is_file():
            if a.dry_run:
                tokenizer = model / "tokenizer"
            else:
                print(f"[run-exl3] converting HuggingFace tokenizer -> {model / 'tokenizer'} ...", flush=True)
                subprocess.run(
                    [sys.executable, str(ROOT / "tools/exl3/tokenizer_to_pack.py"),
                     "--hf", str(model), "--out", str(model)],
                    check=True,
                )
                tokenizer = model / "tokenizer"
    if tokenizer is None or (not a.dry_run and not (tokenizer / "vocab.json").is_file()):
        raise experts.Refused("no pack-layout tokenizer found; run tools/exl3/tokenizer_to_pack.py "
                              "--hf MODEL --out MODEL, then pass --tokenizer MODEL/tokenizer")
    cpu_key = "STRATA_MIMO_CPU_TIER" if a.family == "mimo" else "STRATA_EXL3_CPU_TIER"
    cpu = a.cpu == "on" or (a.cpu == "auto" and (a.family == "mimo" or a.peer_device is None))
    if a.cpu == "auto" and cpu_key in os.environ:
        cpu = os.environ[cpu_key] != "0"
    env = {"HIP_VISIBLE_DEVICES": ",".join(map(str, gpus)),
           "STRATA_EXL3_RESIDENT": a.resident, cpu_key: "1" if cpu else "0"}
    if sys.platform.startswith("linux"):
        env["GPU_PINNED_MIN_XFER_SIZE"] = os.environ.get("GPU_PINNED_MIN_XFER_SIZE", "1048576")
        env["HSA_USERPTR_FOR_PAGED_MEM"] = os.environ.get("HSA_USERPTR_FOR_PAGED_MEM", "0")
    if os.environ.get("STRATA_EXL3_AR_GRAPH"):   # 0 turns the zero-doorbell expert graph off (on by default)
        env["STRATA_EXL3_AR_GRAPH"] = os.environ["STRATA_EXL3_AR_GRAPH"]
    workers = a.cpu_threads or int(os.environ.get(
        "STRATA_MIMO_CPU_WORKERS" if a.family == "mimo" else "STRATA_EXL3_CPU_THREADS",
        str(experts.cpu_worker_cap())))
    if cpu:
        env["STRATA_MIMO_CPU_WORKERS" if a.family == "mimo" else "STRATA_EXL3_CPU_THREADS"] = str(workers)
    if a.aux_cpus is not None:
        env["STRATA_AUX_CPUS"] = a.aux_cpus
    lt_tuning = resolve_hipblaslt_tuning(a, gpus)
    if lt_tuning is not None:
        env["STRATA_HIPBLASLT_TUNING"] = lt_tuning
    args = ["--exl3", str(model)]
    if a.family == "qwen":
        if a.resident == "peer":
            env["STRATA_EXL3_PEER_PREFILL_BORROW"] = "0"
        elif qwen_16k_peer:
            env["STRATA_EXL3_PEER_PREFILL_BORROW"] = os.environ.get("STRATA_EXL3_PEER_PREFILL_BORROW", "400")
        ple = Path(a.ple_file).expanduser().resolve() if a.ple_file else next(
            (model / n for n in ("ngram_embedding.safetensors", "gram_embedding.safetensors")
             if (model / n).is_file()), None)
        if ple is None or not ple.is_file():
            raise experts.Refused("Qwen's n-gram table is missing; download the complete quant "
                                  "or pass --ple-file")
        # --kv q8_0 (the default; alias q8) reaches the engine as q8_0: Hadamard-rotated 8-bit K/V.
        # Legacy --kv int8 remains accepted in code and passes through unrotated.
        raw_kv = getattr(a, "kv", "q8_0")
        kv_fmt = "fp16" if raw_kv == "f16" else ("q8_0" if raw_kv == "q8" else raw_kv)
        args += ["--ple-exl3", str(ple), "--ple-io", a.ple_io, "--expert-cache", a.expert_cache,
                 "--prefill", str(a.prefill), "--max-context", str(a.max_context), "--kv", kv_fmt,
                 "--vram-reserve-mib", str(a.reserve)]
        if experts_used is not None:
            args += ["--experts", str(experts_used)]
        if token_alpha:
            args += ["--token-alpha"]
        elif token_alpha_env and (token_alpha_opt is False or not token_alpha_env.strip().startswith("0")):
            args += ["--no-token-alpha"]
        if getattr(a, "kv_resident", None) is not None:
            if a.kv_resident < 0:
                raise experts.Refused("--kv-resident must be >= 0")
            args += ["--kv-resident", str(a.kv_resident)]
        if getattr(a, "rope_scaling", None) is not None:
            args += ["--rope-scaling", a.rope_scaling]
        if getattr(a, "rope_scale", None) is not None:
            args += ["--rope-scale", str(a.rope_scale)]
        for flag in ("kv_dc", "kv_cs"):
            v = getattr(a, flag, None)
            if v is not None:
                args += [f"--{flag.replace('_', '-')}", v]
        for flag in ("memory_limit_mib", "conversation_cache_mib", "conversation_cache_slots",
                     "conversation_cache_min_free_mib", "prompt_cache"):
            v = getattr(a, flag, None)
            if v is not None:
                if v < 0:
                    raise experts.Refused(f"--{flag.replace('_', '-')} must be >= 0")
                args += [f"--{flag.replace('_', '-')}", str(v)]
        if getattr(a, "qsa_indexer", None) is not None:
            if a.qsa_indexer < 256 or a.qsa_indexer > 16384 or (a.qsa_indexer % 4) != 0:
                raise experts.Refused("--qsa-indexer must be a multiple of 4 in 256..16384 (e.g. 2048 or 4096)")
            args += ["--qsa-indexer", str(a.qsa_indexer)]
        default_prof = ROOT / ("data/expert-profile-qwen4-35b.bin" if qwen4_moe else "data/expert-profile.bin")
        profile = Path(a.expert_profile).expanduser() if a.expert_profile else default_prof
        if not a.no_expert_profile and profile.is_file():
            args += ["--expert-profile", str(profile)]
        elif a.expert_profile and not a.no_expert_profile:
            raise experts.Refused(f"expert profile not found: {profile}")
        if cpu:
            bw_probe = experts.probe_avx512bw()
            avx512bw = bw_probe is True
            for k, v in experts.QWEN_AUTO_CPU_FLAGS:
                if k == cpu_key:
                    continue
                if k == "STRATA_EXL3_CPU_HYBRID":
                    v = "4" if (avx512bw and qwen4_moe) else ("2" if not avx512bw else v)
                env[k] = os.environ.get(k, v)
            if a.peer_device is not None and a.resident != "peer":
                env["STRATA_EXL3_CPU_HYBRID_PEER"] = os.environ.get("STRATA_EXL3_CPU_HYBRID_PEER", "1")
            if (a.peer_device is None and a.resident == "all" and not a.experts and not a.repack_in_memory
                    and bw_probe is False and experts.probe_avx2() is True):   # DENIED, not merely unknown
                # AVX2 without AVX-512BW: no Band8 repack here, so the arena itself holds the
                # integer-rate experts in the CPU tier's Avx2Swz2 order (the engine permutes
                # while the pinned RAM loads; GPU uploads unpermute on the fly).  The inherited
                # value always wins - STRATA_QWEN_AVX2_SWZ2=0 keeps native tiles.
                env["STRATA_QWEN_AVX2_SWZ2"] = "0" if a.repack_in_memory is False else "memory"
            if "STRATA_QWEN_AVX2_SWZ2" in os.environ:   # an explicit value always wins; the engine refuses a bad one
                env["STRATA_QWEN_AVX2_SWZ2"] = os.environ["STRATA_QWEN_AVX2_SWZ2"]
        mtp_active = False
        if a.draft == "dflash2":
            # the compressed-EXL3 DFlash2 drafter (docs/EXL3.md): the MTP layer is NOT loaded - the
            # engine clears an inherited --mtp itself, and no draft-vocabulary subset is read
            validate_dflash2(a)
            args += draft_args(a)
        elif not getattr(a, "no_mtp", False):
            mtp_dir = a.mtp_dir
            if not mtp_dir and qwen4_moe and a.spec >= 2:
                local_rt = model / "mtp-rt"
                cache_rt = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "strata" / f"mtp-{model.name}"
                for cand in (local_rt, cache_rt):
                    if (cand / "dense.txt").is_file() and (cand / "experts.bin").is_file():
                        mtp_dir = str(cand)
                        break
                if not mtp_dir and "mtp.layers.0.mlp.experts.0.gate_proj.trellis" in wmap:
                    target_rt = local_rt if os.access(model, os.W_OK) else cache_rt
                    if a.dry_run:
                        mtp_dir = str(target_rt)
                    else:
                        print(f"[run-exl3] building MTP runtime from bundled EXL3 tensors -> {target_rt} ...", flush=True)
                        subprocess.run(
                            [sys.executable, str(ROOT / "tools/exl3/mtp_exl3_to_rt.py"),
                             "--model-dir", str(model), "--out", str(target_rt)],
                            check=True,
                        )
                        mtp_dir = str(target_rt)
            if mtp_dir:
                args += ["--mtp", str(Path(mtp_dir).expanduser()), "--spec", str(a.spec),
                         "--spec-min-p", str(a.spec_min_p)]
                mtp_active = a.spec >= 2
            elif a.spec >= 1:
                args += ["--spec", str(a.spec)]
        elif a.spec >= 1:
            args += ["--spec", "1"]
        if batch_mtp_opt is True and not mtp_active:
            raise experts.Refused("--batch-mtp requires active MTP speculative decoding (--mtp-dir or bundled MTP with --spec >= 2)")
        if parallel is not None and parallel >= 2:
            env_bmtp = os.environ.get("STRATA_BATCH_MTP")
            use_batch_mtp = (batch_mtp_opt is True) or (
                batch_mtp_opt is None and mtp_active and (env_bmtp is None or env_bmtp not in ("", "0"))
            )
            if parallel > 8 and not use_batch_mtp:
                raise experts.Refused("--parallel > 8 requires --batch-mtp (with MTP active); plain --parallel supports 2..8 slots")
            if use_batch_mtp:
                args += ["--batch-mtp"]
    else:
        if getattr(a, "qsa_indexer", None) is not None:
            raise experts.Refused("--qsa-indexer is only supported on --family qwen")
        args += ["--dense-q8", "--max-context", str(a.max_context), "--prefill", str(a.prefill)]
        if a.expert_vram is not None:
            args += ["--expert-vram", str(a.expert_vram)]
        if cpu:
            args += ["--cpu-tier"]
        if a.drafter:
            args += ["--dflash", str(Path(a.drafter).expanduser())]
        # MiMo remains a separate experimental path, not Qwen's default profile.
        for k, v in experts.MIMO_AUTO_FLAGS:
            env[k] = os.environ.get(k, v)
        if cpu:
            for k, v in experts.MIMO_AUTO_CPU_FLAGS:
                env[k] = os.environ.get(k, v)
        env["STRATA_MIMO_LOAD_MTP"] = "0"
        env["STRATA_MIMO_DENSE_CACHE"] = "0"
        env["STRATA_EXL3_VARIABLE_EXPERT_BITS"] = "1"
        env["STRATA_MIMO_WINDOW_GPU_HITS"] = os.environ.get("STRATA_MIMO_WINDOW_GPU_HITS", "1")
        env["STRATA_MIMO_WINDOW_DEVICE_MISSES"] = os.environ.get("STRATA_MIMO_WINDOW_DEVICE_MISSES", "1")
        if a.peer_device is not None:
            env["STRATA_MIMO_PEER_DEVICE_RESULTS"] = os.environ.get("STRATA_MIMO_PEER_DEVICE_RESULTS", "1")
    if a.peer_device is not None:
        args += ["--peer-device", str(a.peer_device)]
        if getattr(a, "peer_p2p", None) is not None and a.family == "qwen":
            args += ["--peer-p2p", a.peer_p2p]
        if getattr(a, "peer_prefill_pipe", False) and a.family == "qwen":
            args += ["--peer-prefill-pipe"]
            env["STRATA_EXL3_PREFILL_BORROW"] = os.environ.get("STRATA_EXL3_PREFILL_BORROW", "0")
        if a.family == "qwen":
            args += ["--peer-reserve-mib", str(a.peer_reserve)]
            # The inherited engine's unset cap is only 256 experts. Let its
            # existing byte-budget check fill the card instead of hard-coding
            # 10200/7200 slots for the developer's cards and quantization.
            args += ["--peer-slots", str(a.peer_slots if a.peer_slots is not None else 65535)]
        else:
            if a.peer_slots is not None:
                raise experts.Refused("MiMo uses --expert-vram and STRATA_MIMO_PEER_RESERVE_MIB, not --peer-slots")
            env["STRATA_MIMO_PEER_RESERVE_MIB"] = str(a.peer_reserve)
    if vision:
        args.append("--vision")
    for name in ("prompt_cache", "prompt_cache_every"):
        value = getattr(a, name, None)
        if value is not None:
            flag = "--" + name.replace("_", "-")
            if value < 0:
                raise experts.Refused(f"{flag} must be non-negative")
            args += [flag, str(value)]
    engine_log = getattr(a, "engine_log", None)
    model_name = getattr(a, "model_name", None)
    reasoning_effort = getattr(a, "reasoning_effort", None)
    if reasoning_effort is None and a.family == "qwen":
        reasoning_effort = "xhigh"
    temp = getattr(a, "temperature", None)
    top_p = getattr(a, "top_p", None)
    top_k = getattr(a, "top_k", None)
    if temp is not None and temp < 0:
        raise experts.Refused("--temperature must be >= 0 (0 = greedy)")
    if top_p is not None and not (0 < top_p <= 1):
        raise experts.Refused("--top-p must satisfy 0 < top_p <= 1")
    if top_k is not None and not (1 <= top_k <= 64):
        raise experts.Refused("--top-k must be an integer in 1..64")
    sampling = {}
    if a.family == "qwen":
        eff_temp = 1.0 if temp is None else float(temp)
        sampling["temperature"] = eff_temp
        if eff_temp > 0 or top_p is not None:
            sampling["top_p"] = 0.95 if top_p is None else float(top_p)
        if eff_temp > 0 or top_k is not None:
            sampling["top_k"] = 20 if top_k is None else int(top_k)
    else:
        if temp is not None:
            sampling["temperature"] = float(temp)
        if top_p is not None:
            sampling["top_p"] = float(top_p)
        if top_k is not None:
            sampling["top_k"] = int(top_k)
    return {"exe": str(Path(a.engine_bin).expanduser().resolve()), "cwd": str(ROOT),
            "backend": "hip", "gpu": gpus, "tokenizer": str(tokenizer),
            "lib_dirs": _default_rocm_lib_dirs(),
            **({"reasoning_effort": reasoning_effort} if reasoning_effort is not None else {}),
            **({"sampling": sampling} if sampling else {}),
            **({"reasoning_close_retry": True, "tool_call_recovery": True} if qwen4_moe else {}),
            **({"parallel": parallel} if (parallel is not None and parallel >= 2) else {}),
            **({"model_name": model_name} if model_name else {}),
            **({"log": str(engine_log.expanduser().resolve())} if engine_log else {}),
            **({"vision": vision} if vision else {}),
            **({"arch": "mimo_v2"} if a.family == "mimo" else {}), "env": env, "args": args}


def main(argv=None):
    p = parser()
    a, server_args = p.parse_known_args(argv)
    try:
        if not a.dry_run:
            try:
                import regex as _regex  # noqa: F401
            except ModuleNotFoundError:
                raise experts.Refused(
                    f"Python interpreter ({sys.executable}) is missing 'regex'; create/activate .venv first:\n"
                    "  python3 -m venv .venv && .venv/bin/pip install -r requirements.txt -r tools/exl3/requirements.txt"
                ) from None
        cfg = make_config(a)
        if not a.dry_run and not os.access(cfg["exe"], os.X_OK):
            raise experts.Refused(f"engine missing: {cfg['exe']}; build the strata target first")
        with tempfile.TemporaryDirectory(prefix="strata-exl3-config-") as tmp:
            path = Path(tmp) / "config.json"
            path.write_text(json.dumps(cfg), encoding="utf-8")
            extra = ["--host", a.host, "--port", str(a.port)]
            if a.api_key:
                extra += ["--api-key", a.api_key]
            if a.open:
                extra += ["--open"]
            server_args = server_args[1:] if server_args[:1] == ["--"] else server_args
            if any(x.split("=", 1)[0] in ("--host", "--port", "--api-key", "--config", "--engine")
                   for x in server_args):
                raise experts.Refused("pass host/port/key before '--'; server config/engine overrides are not accepted here")
            extra += server_args
            repack_mem = a.repack_in_memory
            if repack_mem is None:
                repack_mem = False
                if (a.family == "qwen" and a.peer_device is None and not a.experts
                        and cfg["env"].get("STRATA_EXL3_RESIDENT") == "all"
                        and cfg["env"].get("STRATA_EXL3_CPU_TIER") == "1"
                        and "STRATA_QWEN_BAND8" not in os.environ
                        and "STRATA_EXL3_BAND8_CACHE" not in os.environ
                        and experts.probe_gfx11() is True
                        and experts.probe_avx512bw() is True):
                    mdir = Path(a.model_dir).expanduser().resolve()
                    wm = experts.read_weight_map(str(mdir))
                    if wm and all((mdir / s).is_file() for s in set(wm.values())):
                        try:
                            fam, geom = experts.detect_family(str(mdir), wm)
                            prefs, _ = experts.expert_prefixes(fam, geom)
                            experts.payload_estimate(str(mdir), wm, prefs[:1] + prefs[-1:] + prefs[::max(1, len(prefs)//64)])
                            repack_mem = True
                        except experts.Refused:
                            repack_mem = False
            return experts.cmd_launch(argparse.Namespace(
                config=str(path), experts=a.experts, repack_in_memory=bool(repack_mem),
                single_gpu=False, performance="baseline", server=None, python=sys.executable,
                dry_run=a.dry_run, server_args=extra), ROOT)
    except (experts.Refused, ValueError) as e:
        p.error(str(e))


if __name__ == "__main__":
    sys.exit(main())
