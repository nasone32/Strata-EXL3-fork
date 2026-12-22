#!/usr/bin/env python3
"""Portable EXL3 server entry point. No machine-specific model paths or presets."""
import argparse
import ctypes
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

import strata_experts as experts

ROOT = Path(__file__).resolve().parents[1]


class _ArgumentParser(argparse.ArgumentParser):
    """Remember which options were explicit so family-specific no-op flags can be refused."""

    def parse_known_args(self, args=None, namespace=None):
        ns, remaining = super().parse_known_args(args, namespace)
        argv = sys.argv[1:] if args is None else args
        options = {option: action.dest for action in self._actions for option in action.option_strings}
        explicit = set()
        for arg in argv:
            if arg == "--":
                break
            dest = options.get(arg.split("=", 1)[0])
            if dest is not None:
                explicit.add(dest)
        ns._explicit_options = explicit
        return ns, remaining


def _is_qwen4_moe(model_dir: Path) -> bool:
    try:
        cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
        return cfg.get("model_type") == "qwen4_moe"
    except Exception:
        return False


def _is_mistral5(model_dir: Path) -> bool:
    if True:
        try:
            cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
            return cfg.get("model_type") == "mistral5" or "mistral5_params" in cfg
        except Exception:
            return False


def _mistral5_default_reasoning_effort(tokenizer: Path) -> str | None:
    """Use the checkpoint builder's default when present; the family fallback is high."""
    try:
        data = json.loads((tokenizer / "tekken.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return "high"
    builder = data.get("model_settings_builder")
    if builder is None:
        return "high"
    if not isinstance(builder, dict):
        return "high"
    reasoning = builder.get("reasoning_effort")
    return (reasoning.get("default") or "high") if isinstance(reasoning, dict) else "high"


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
    """Resolve STRATA_HIPBLASLT_TUNING for Qwen/MiMo/Mistral 5 EXL3 launches.

    Mistral 5 deliberately uses the shared prefill GEMM for multi-row BF16 projections, so this one tuning
    setting is relevant there too; its Qwen CPU/residency environment defaults are not.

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


def _prefill_value(text):
    if text == "auto":
        return text
    try:
        return int(text)
    except ValueError:
        raise argparse.ArgumentTypeError("use a numeric chunk such as 512 or auto") from None


def parser():
    p = _ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("--family", choices=("qwen", "mimo", "mistral5"), default="qwen")
    p.add_argument("--model-dir", default=os.environ.get("STRATA_EXL3_MODEL"),
                   help="local EXL3 directory (or STRATA_EXL3_MODEL)")
    p.add_argument("--tokenizer", default=os.environ.get("STRATA_EXL3_TOKENIZER"),
                   help="converted tokenizer directory; otherwise detected in the model")
    p.add_argument("--engine-bin", default=None)
    p.add_argument("--engine-log", type=Path, help="append engine diagnostics to this file")
    p.add_argument("--vision", choices=("yes", "no", "none", "cpu", "gpu", "peer"), default="no",
                   help="images: cpu, gpu (primary; Qwen default for yes), peer, or yes (Mistral 5 defaults to cpu 0-VRAM) (default: no)")
    p.add_argument("--mmproj", type=Path, default=None, help="mmproj-*.gguf vision projector path (Mistral 5)")
    p.add_argument("--vision-exe", type=Path, default=None, help="strata-vision binary path (Mistral 5)")
    p.add_argument("--vision-python", type=Path, help="Python with PyTorch for the EXL3 image encoder")
    p.add_argument("--vision-tokens", type=int, help="maximum image tokens per picture (default: 1024)")
    p.add_argument("--gpu", default=os.environ.get("STRATA_EXL3_GPUS"),
                   help="physical GPU list, default 0 (0,1 when a peer is requested)")
    p.add_argument("--peer-device", type=int, default=os.environ.get("STRATA_EXL3_PEER_DEVICE"),
                   help="peer index within the visible --gpu list; usually 1")
    p.add_argument("--peer-p2p", choices=("off", "auto", "on"), default=None,
                   help="PCIe BAR1 peer-to-peer decode mode (default: engine auto probe)")
    p.add_argument("--peer-balance", metavar="auto|on|off|PERCENT",
                   help="Qwen4: auto (default) tries 50/50 on compatible 2-GPU RDNA3/4 pairs, on tries 50/50, off uses overflow, or set peer share 1..75")
    p.add_argument("--enable-p2p", dest="peer_p2p", action="store_const", const="auto",
                   help="alias for --peer-p2p auto")
    p.add_argument("--peer-prefill-pipe", action="store_true",
                   help="experimental 2-GPU chunk pipeline prefill (clones upper layers onto peer GPU)")
    p.add_argument("--peer-prefill-borrow", choices=("on", "off"),
                   help="NemoChonk: temporarily reuse expert VRAM on both GPUs for large prompt chunks")
    p.add_argument("--resident", choices=("all", "peer", "0"),
                   default=os.environ.get("STRATA_EXL3_RESIDENT", "all"))
    p.add_argument("--cpu", choices=("auto", "on", "off"), default="auto",
                   help="auto: one-GPU Qwen, single-slot Qwen3.8 BAR1 P2P with AVX-512BW and --resident all, MiMo, or single-GPU NemoChonk with RAM spill")
    p.add_argument("--cpu-threads", type=int, help="CPU expert workers (default at most 8, NemoChonk at most 14)")
    p.add_argument("--cpu-experts", type=int, help="NemoChonk: maximum cold experts per MoE window (1..80)")
    p.add_argument("--aux-cpus", default=os.environ.get("STRATA_AUX_CPUS"),
                   help="auxiliary thread affinity: list, auto, or off; default unpinned")
    p.add_argument("--expert-cache", default=os.environ.get("STRATA_EXL3_EXPERT_CACHE", "auto"))
    p.add_argument("--peer-slots", type=int, default=None,
                   help="Qwen peer cap; default fills the engine's free-VRAM budget")
    p.add_argument("--max-context", type=int, help="default: Qwen and NemoChonk 65536, MiMo 16384")
    p.add_argument("--kv", choices=("fp16", "f16", "fp32", "int8", "q8_0", "q8", "q4_0", "k8v4"), default="q8_0",
                   help="NemoChonk: q8_0 (default), q8 or fp32. Qwen: q8_0 (default), q8, f16/fp16 for 16-bit; "
                        "k8v4 or q4_0 for tighter VRAM)")
    p.add_argument("--kv-resident", type=int, default=None,
                   help="KV streaming: resident rows in VRAM, full KV mirrored in RAM (NemoChonk requires q8_0)")
    p.add_argument("--qsa-indexer", type=int, default=None,
                   help="Qwen QSA sparse-attention selection budget in cells/query (default: 2048; e.g. 4096)")
    p.add_argument("--prefill", type=_prefill_value, metavar="N|auto",
                   help="Qwen: 8192 or engine auto; NemoChonk: 1..8192, auto uses 512; MiMo: 512")
    p.add_argument("--hipblaslt-tuning", default=os.environ.get("STRATA_HIPBLASLT_TUNING") or "auto",
                   help="hipBLASLt prefill tuning table: auto (default), off, or path to a table")
    p.add_argument("--prompt-cache", type=int, default=None,
                   help="retained prompt checkpoints; omit for engine default, 0 disables")
    p.add_argument("--prompt-cache-every", type=int, default=None,
                   help="periodic checkpoint interval in prompt tokens; omit for engine default")
    p.add_argument("--qwen-16k-peer", action="store_true",
                   help="native 4.05 bpw on 2×7900 XTX: 16384-token prefill, 7200 peer slots, prompt loan")
    p.add_argument("--expert-vram", type=float, help="MiMo: primary expert budget, GiB")
    p.add_argument("--reserve", "--vram-reserve-mib", type=int, default=2048, help="primary free-VRAM reserve, MiB (vision is counted separately)")
    p.add_argument("--peer-reserve", "--peer-reserve-mib", dest="peer_reserve", type=int, default=4096,
                   help="peer free-VRAM reserve, MiB (vision is counted separately)")
    p.add_argument("--expert-profile", help="optional measured expert placement profile")
    p.add_argument("--no-expert-profile", action="store_true")
    p.add_argument("--ple-file", default=os.environ.get("STRATA_EXL3_PLE_FILE"))
    p.add_argument("--ple-io", choices=("direct", "mmap", "ram"),
                   default=os.environ.get("STRATA_EXL3_PLE_IO", "direct"),
                   help="Qwen n-gram table I/O mode (default: direct; mmap uses OS page cache)")
    p.add_argument("--mtp-dir", default=os.environ.get("STRATA_EXL3_MTP_DIR"))
    p.add_argument("--no-mtp", action="store_true",
                   help="refused; use --draft mtp (default), or --spec 0 to disable drafting on NemoChonk")
    p.add_argument("--draft", choices=("mtp", "suffix", "dflash2", "auto-df2"), default="mtp",
                   help="NemoChonk: mtp (default) or suffix. Qwen: mtp (default), dflash2 (solo compressed-EXL3 DFlash2, needs "
                        "--dflash2-dir), or auto-df2 (DFlash2 when 1 request is active + MTP batch slots when "
                        "--parallel >= 2 / vision images run concurrently)")
    p.add_argument("--dflash2-dir", default=os.environ.get("STRATA_EXL3_DFLASH2_DIR"),
                   help="the DFlash2 drafter's model directory (config.json + model.safetensors)")
    p.add_argument("--spec", type=int, default=None,
                   help="speculative window (NemoChonk: 0..7, default 4; Qwen4-35B MTP: 3, Qwen3.8 MTP: 4, DFlash2: 6)")
    p.add_argument("--spec-min-p", type=float, default=0.5)
    p.add_argument("--parallel", "--slots", "--batch", dest="parallel", type=int, default=None,
                   help="concurrent requests (default 1; NemoChonk 1..4; Qwen normally 1..8)")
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
    p.add_argument("--reasoning-effort", choices=("none", "low", "medium", "high", "xhigh", "max"),
                   default=os.environ.get("STRATA_REASONING_EFFORT") or None,
                   help="default thinking effort for requests omitting reasoning_effort "
                        "(Qwen default: xhigh; Mistral 5 default: high)")
    p.add_argument("--session-save-reclaim", action="store_true",
                   help="reclaim parked conversations before retrying a RAM-limited session save")
    p.add_argument("--conversation-cache-min-free-mib", type=int, help="available RAM floor for parking and sessions")
    p.add_argument("--session-min-free-mib", type=int, help="free disk space to retain after a session save")
    p.add_argument("--memory-limit-mib", type=int, help="additional RAM cap for the conversation memory guard")
    p.add_argument("--reasoning-preserve", choices=("on", "off"),
                   default=os.environ.get("STRATA_REASONING_PRESERVE") or None,
                   help="NemoChonk (Mistral 5) only: whether past assistant turns keep their [THINK] blocks in "
                        "the prompt (default: off to shorten prompts and avoid multi-turn copy loops; pass "
                        "on to retain previous thinking). Other families ignore it. A request's "
                        "chat_template_kwargs.preserve_thinking wins")
    p.add_argument("--temperature", type=float, default=None,
                   help="default sampling temperature for requests omitting temperature (Qwen/Mistral 5 default: 1.0; 0 = greedy)")
    p.add_argument("--top-p", type=float, default=None,
                   help="default nucleus sampling top_p (Qwen default: 0.95; Mistral 5 default: 1.0)")
    p.add_argument("--top-k", type=int, default=None,
                   help="default sampling top_k (Qwen/MiMo launcher: 1..64, Qwen default 20; Mistral 5: 0..64, "
                        "default 0). Mistral 5 zero means true top-k off over the full vocabulary. Performance "
                        "caveat: general top_p<1 and penalties use synchronous host full-sort; the no-penalty "
                        "device top_p=1 path uses full-vocabulary ordering. Other families retain the shared "
                        "engine's 0==64 compatibility.")
    p.add_argument("--min-p", type=float, default=None,
                   help="default minimum-probability sampling min_p in 0..1 (Mistral 5 default: 0.005)")
    p.add_argument("--repack-in-memory", dest="repack_in_memory", action="store_true", default=None,
                   help="permute routed experts into Band-8 in RAM at startup (auto on 1-GPU Qwen with AVX-512BW)")
    p.add_argument("--no-repack-in-memory", dest="repack_in_memory", action="store_false",
                   help="keep native tile layout in RAM instead of permuting into Band-8 (AVX-512BW) "
                        "or Avx2Swz2 (AVX2) at startup")
    p.add_argument("--control-vector", action="append", default=None,
                   help="control-vector GGUF path (repeatable; scale 1.0)")
    p.add_argument("--control-vector-scaled", action="append", default=None,
                   help="FILE:SCALE control-vector GGUF (repeatable or comma-separated)")
    p.add_argument("--cvec-mode", "--control-vector-mode", dest="cvec_mode",
                   choices=("project", "project-pos", "add"), default=None,
                   help="control-vector mode: project, project-pos, or add")
    p.add_argument("--control-vector-layer-range", nargs=2, type=int, metavar=("START", "END"), default=None,
                   help="1-based inclusive layer range for control vectors")
    p.add_argument("--cvec-dir", default=None,
                   help="control-vector layer mapping: per-layer (default) or single:L")
    p.add_argument("--decensor", metavar="GGUF_PATH",
                   default=os.environ.get("STRATA_EXL3_DECENSOR") or None,
                   help="refusal-ablation control-vector GGUF shorthand (loads with --cvec-mode project and --decensor-strength)")
    p.add_argument("--decensor-strength", type=float, default=1.0,
                   help="projection strength for --decensor (default: 1.0)")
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
    """The engine's DFlash2 arguments (also the tested contract): --draft dflash2|auto-df2, the model directory,
    the window - and for pure dflash2 NOTHING else (no --mtp / --spec-min-p / vocab flag leaks)."""
    return ["--draft", a.draft, "--draft-model", str(Path(a.dflash2_dir).expanduser()), "--spec", str(a.spec)]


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
        return None
    if a.family != "qwen":
        raise experts.Refused("--experts <count> is only supported on --family qwen")
    if not 1 <= n <= 32:
        raise experts.Refused("--experts count must be in 1..32")
    a.experts = None
    return n


def _mistral5_options(a):
    explicit = a._explicit_options
    for dest, key, enabled, disabled in (("kv", "STRATA_M5_KV_Q8", "q8_0", "fp32"),
                                         ("draft", "STRATA_M5_MTP", "mtp", "suffix")):
        if dest not in explicit:
            value = os.environ.get(key) or "1"
            if value not in ("0", "1"):
                raise experts.Refused(f"{key} must be 0 or 1; use --{dest} {enabled} or --{dest} {disabled}")
            setattr(a, dest, enabled if value == "1" else disabled)
    if a.kv == "q8":
        a.kv = "q8_0"
    if a.kv not in ("q8_0", "fp32"):
        raise experts.Refused(f"NemoChonk: --kv {a.kv} is not supported; use --kv q8_0 or --kv fp32")
    if a.draft not in ("mtp", "suffix") or a.no_mtp:
        requested = "--no-mtp" if a.no_mtp else f"--draft {a.draft}"
        raise experts.Refused(f"NemoChonk: {requested} is not supported; use --draft mtp (bundled), "
                              "--draft suffix or --spec 0 to disable drafting")
    if a.kv_resident and a.kv_resident > 0 and a.kv != "q8_0":
        raise experts.Refused("NemoChonk: --kv-resident requires --kv q8_0; for fp32 use --kv-resident 0")
    if a.kv_resident and not 256 <= a.kv_resident <= 2147483647:
        raise experts.Refused("NemoChonk: use --kv-resident 0 or 256..2147483647")
    if a.prefill == "auto":
        a.prefill = 512
    for name, lo, hi in (("max_context", 256, 2147483647), ("prefill", 1, 8192), ("spec", 0, 7),
                         ("prompt_cache", 0, 64), ("prompt_cache_every", 0, 10000000),
                         ("parallel", 1, 4), ("cpu_threads", 1, 256), ("cpu_experts", 1, 80)):
        value = getattr(a, name)
        if value is not None and not lo <= value <= hi:
            raise experts.Refused(f"NemoChonk: use --{name.replace('_','-')} {lo}..{hi} (got {value})")
    if a.batch_mtp and (a.draft != "mtp" or a.spec == 0):
        raise experts.Refused("NemoChonk: --batch-mtp needs --draft mtp and --spec 1..7; otherwise omit --batch-mtp")
    if a.peer_device is None and explicit.intersection({"peer_reserve", "peer_p2p"}):
        raise experts.Refused("NemoChonk: peer options need --gpu 0,1 --peer-device 1; omit them for one GPU")
    if a.peer_device is not None and a.peer_p2p == "off":
        raise experts.Refused("NemoChonk requires peer access on two GPUs; use --peer-p2p auto or a single GPU")
    if a.vision in ("no", "none") and explicit.intersection({"mmproj", "vision_exe", "vision_tokens"}):
        raise experts.Refused("NemoChonk: enable --vision cpu or --vision gpu before setting encoder options")
    if a.vision == "peer" and a.peer_device is None:
        raise experts.Refused("NemoChonk: --vision peer needs --peer-device 1; use --vision cpu for zero VRAM")
    if "vision_python" in explicit:
        raise experts.Refused("NemoChonk uses --vision-exe PATH and --mmproj FILE; omit --vision-python")
    if "resident" not in explicit:
        a.resident = "all"
    for key in ("dflash2_dir", "mtp_dir", "drafter", "spec_min_p", "decensor_strength", "qsa_indexer",
                "peer_slots", "peer_prefill_pipe", "qwen_16k_peer", "expert_vram", "expert_cache",
                "expert_profile", "no_expert_profile", "ple_file", "ple_io", "token_alpha", "resident",
                "aux_cpus", "repack_in_memory"):
        if key in explicit:
            flag = "--" + key.replace("_", "-")
            if key in ("repack_in_memory", "token_alpha") and not getattr(a, key):
                flag = "--no-" + flag[2:]
            hint = "omit this option"
            if key in ("dflash2_dir", "mtp_dir", "drafter", "spec_min_p"):
                hint = "use --draft mtp --spec 4 without an external drafter"
            elif key in ("peer_slots", "peer_prefill_pipe", "qwen_16k_peer"):
                hint = "use --gpu 0,1 --peer-device 1 --prefill 512"
            elif key in ("resident", "expert_cache", "expert_vram"):
                hint = "use --reserve and --peer-reserve for VRAM budgets"
            raise experts.Refused(f"{flag} is not supported on --family mistral5; {hint}")


def make_config(a):
    if a.family == "mistral5":
        _mistral5_options(a)
    elif a.cpu_experts is not None:
        raise experts.Refused("--cpu-experts requires --family mistral5; use --cpu-threads to tune workers")
    elif a.kv == "fp32" or a.draft == "suffix":
        raise experts.Refused("--kv fp32 and --draft suffix are NemoChonk-only; omit them for this family")
    if a.family == "mimo" and a.prefill == "auto":
        raise experts.Refused("MiMo requires a numeric prefill; use --prefill 512")
    if getattr(a, "no_mtp", False):
        raise experts.Refused(
            "--no-mtp is not supported in server mode; use either --draft mtp (default) "
            "or --draft dflash2 / --draft auto-df2."
        )
    if a.family == "mistral5":
        if a.experts is not None:
            raise experts.Refused(
                "--experts is not supported on --family mistral5: its two-projection mul24 experts "
                "do not use the three-projection mul1 packed-expert format; omit --experts"
            )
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
    cvec_paths = getattr(a, "control_vector", None) or []
    cvec_scaled = getattr(a, "control_vector_scaled", None) or []
    cvec_mode = getattr(a, "cvec_mode", None)
    cvec_range = getattr(a, "control_vector_layer_range", None)
    cvec_dir = getattr(a, "cvec_dir", None)
    decensor = getattr(a, "decensor", None)
    decensor_strength = getattr(a, "decensor_strength", 1.0)
    if not math.isfinite(decensor_strength) or decensor_strength <= 0:
        raise experts.Refused("--decensor-strength must be > 0")
    any_cvec = bool(cvec_paths or cvec_scaled or cvec_mode or cvec_range or cvec_dir or decensor or decensor_strength != 1.0)
    if a.family != "qwen" and any_cvec:
        raise experts.Refused("control vectors / --decensor are currently supported on --family qwen only")
    if cvec_range is not None:
        cvec_start, cvec_end = int(cvec_range[0]), int(cvec_range[1])
        if cvec_start < 1 or cvec_end < cvec_start:
            raise experts.Refused("--control-vector-layer-range START END requires START >= 1 and END >= START")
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
    a.prefill = a.prefill or (512 if a.family in ("mimo", "mistral5") else 8192)
    if a.draft in ("dflash2", "auto-df2"):
        if a.spec is None:
            a.spec = 6
        validate_dflash2(a)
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
    if getattr(a, "peer_prefill_borrow", None) is not None and (a.family != "mistral5" or a.peer_device is None):
        raise experts.Refused("--peer-prefill-borrow requires --family mistral5 with --peer-device")
    if getattr(a, "peer_balance", None) is not None:
        if a.family != "qwen" or a.peer_device is None:
            raise experts.Refused("--peer-balance requires --family qwen with --peer-device")
        if a.peer_balance not in ("auto", "on", "off") and a.peer_balance not in map(str, range(1, 76)):
            raise experts.Refused("--peer-balance must be auto, on, off, or a peer percentage from 1 to 75")
    parallel = getattr(a, "parallel", None)
    batch_mtp_opt = getattr(a, "batch_mtp", None)
    if parallel is not None and parallel < 1:
        raise experts.Refused("--parallel/--slots/--batch must be >= 1")
    if batch_mtp_opt is True and (parallel is None or parallel < 2):
        raise experts.Refused("--batch-mtp requires --parallel 2 or higher")
    if parallel is not None and parallel >= 2:
        if a.family not in ("qwen", "mistral5"):
            raise experts.Refused("--parallel >= 2 is only supported on --family qwen and --family mistral5")
        if a.resident == "peer":
            raise experts.Refused("--parallel >= 2 cannot combine with --resident peer (use default --resident all)")
        if getattr(a, "peer_prefill_pipe", False):
            raise experts.Refused("--parallel >= 2 cannot combine with --peer-prefill-pipe")
        if a.draft == "dflash2":
            raise experts.Refused("--parallel >= 2 is not supported with --draft dflash2 "
                                  "(use --draft auto-df2 for DFlash2 solo + MTP parallel slots, or default MTP)")
    if not a.engine_bin:
        a.engine_bin = _default_engine_bin(qwen4_moe=qwen4_moe)
    wmap = experts.read_weight_map(str(model))
    family, _ = experts.detect_family(str(model), wmap)
    want = {"mimo": "mimo_v2", "qwen": "qwen4exp", "mistral5": "mistral5"}[a.family]
    if family != want:
        raise experts.Refused(f"--family {a.family} does not match this model ({family})")
    if a.host not in ("127.0.0.1", "localhost", "::1") and not a.api_key:
        raise experts.Refused("--api-key is required with a non-local --host")
    if a.family != "mistral5" and a.resident == "peer" and a.peer_device is None:
        raise experts.Refused("--resident peer requires --peer-device")
    if a.resident == "peer" and a.family == "qwen":
        if a.experts or a.repack_in_memory or os.environ.get("STRATA_QWEN_BAND8", "0") not in ("", "0") or \
                os.environ.get("STRATA_QWEN_AVX2_SWZ2", "0") not in ("", "0"):
            raise experts.Refused("Qwen --resident peer requires native, unrepacked experts")
        if os.environ.get("STRATA_EXL3_PEER_PREFILL", "1") == "0":
            raise experts.Refused("Qwen --resident peer requires peer prefill")
        if os.environ.get("STRATA_EXL3_CPU_HYBRID_PEER", "0") not in ("", "0"):
            raise experts.Refused("Qwen --resident peer cannot use STRATA_EXL3_CPU_HYBRID_PEER")
    if a.max_context < 1 or (a.prefill != "auto" and a.prefill < 1) or min(a.reserve, a.peer_reserve) < 0:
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
    if a.family == "mistral5" and (len(gpus) > 2 or (len(gpus) == 2 and a.peer_device is None)):
        raise experts.Refused("NemoChonk: use --gpu 0 for one card or --gpu 0,1 --peer-device 1 for two")
    if a.peer_device is None and len(gpus) != 1:
        raise experts.Refused("multiple GPUs need --peer-device in this launcher; for a layer split, use a server "
                              "config with --layer-split")
    vision = None
    vision_mode = getattr(a, "vision", "no")
    vision_tokens = getattr(a, "vision_tokens", None)
    if vision_tokens is not None and vision_tokens < 1:
        raise experts.Refused("--vision-tokens must be positive")
    if vision_mode not in ("no", "none"):
        if a.family not in ("qwen", "mistral5"):
            raise experts.Refused("--vision is only supported on Qwen EXL3 and Mistral 5 EXL3")
        if a.family == "mistral5":
            mmproj = getattr(a, "mmproj", None)
            if mmproj is not None:
                mmproj = Path(mmproj).expanduser().resolve()
                if not a.dry_run and not mmproj.is_file():
                    raise experts.Refused(f"--mmproj file not found: {mmproj}")
            else:
                cands = sorted(model.glob("mmproj*.gguf")) + sorted((model.parent / "NemoChonk-llama").glob("mmproj*.gguf"))
                if not cands:
                    raise experts.Refused(f"no mmproj*.gguf found in {model}; pass --mmproj PATH")
                mmproj = cands[0].resolve()
            vexe = getattr(a, "vision_exe", None)
            if vexe is not None:
                vexe = Path(vexe).expanduser().resolve()
            else:
                for cand in (
                    ROOT / "build-vision" / "bin" / "strata-vision",
                    (Path(a.engine_bin).expanduser().parent / "strata-vision") if a.engine_bin else None,
                    shutil.which("strata-vision"),
                ):
                    if cand is not None and Path(cand).is_file():
                        vexe = Path(cand).resolve()
                        break
            if vexe is None:
                vexe = (ROOT / "build-vision" / "bin" / "strata-vision").resolve()
            if not a.dry_run and not os.access(vexe, os.X_OK):
                raise experts.Refused(f"strata-vision binary missing/not executable: {vexe}")
            use_gpu = vision_mode in ("gpu", "peer")
            vision = {"exe": str(vexe), "mmproj": str(mmproj), "gpu": use_gpu}
            if vision_mode == "peer":
                vision["cuda_device"] = str(gpus[a.peer_device])
            if vision_tokens is not None:
                vision["max_tokens"] = vision_tokens
        else:
            if vision_mode == "peer" and a.peer_device is None:
                raise experts.Refused("--vision peer requires --peer-device")
            pipe = os.environ.get("STRATA_EXL3_PF_PIPE", "0")
            if getattr(a, "peer_prefill_pipe", False) or (pipe and not pipe.startswith("0")):
                raise experts.Refused("--vision cannot combine with the peer prefill pipeline")
            if a.draft == "dflash2" and parallel is not None and parallel >= 2:
                raise experts.Refused("--vision with --parallel >= 2 requires --draft auto-df2 or --draft mtp")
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
    if a.family == "mistral5":
        if a.tokenizer:
            tokenizer = Path(a.tokenizer).expanduser().resolve()
        elif (model / "tekken.json").is_file():
            tokenizer = model
        else:
            tokenizer = next((t for t in (model / "tokenizer", model) if (t / "tekken.json").is_file()), None)
    elif a.tokenizer:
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
    if a.family == "mistral5":
        if tokenizer is None or not (tokenizer / "tekken.json").is_file():
            raise experts.Refused("no tekken.json tokenizer found in the Mistral 5 model directory")
    elif tokenizer is None or (not a.dry_run and not (tokenizer / "vocab.json").is_file()):
        raise experts.Refused("no pack-layout tokenizer found; run tools/exl3/tokenizer_to_pack.py "
                              "--hf MODEL --out MODEL, then pass --tokenizer MODEL/tokenizer")
    if a.family == "mistral5":
        cpu_key = None
        cpu = False
        env = {"HIP_VISIBLE_DEVICES": ",".join(map(str, gpus))}
        if getattr(a, "peer_prefill_borrow", None) is not None:
            env["STRATA_M5_EP_BORROW"] = "1" if a.peer_prefill_borrow == "on" else "0"
    else:
        cpu_key = "STRATA_MIMO_CPU_TIER" if a.family == "mimo" else "STRATA_EXL3_CPU_TIER"
        quota_key = "STRATA_EXL3_P2P_CPU_SINGLETONS"
        p2p_mode = a.peer_p2p or os.environ.get("STRATA_EXL3_PEER_P2P", "auto")
        peer_assist = (
            a.family == "qwen" and not qwen4_moe and a.peer_device is not None
            and a.resident == "all" and (parallel or 1) == 1 and not a.peer_prefill_pipe
            and p2p_mode not in ("0", "off", "false")
            and os.environ.get("STRATA_EXL3_PEER_DEVICE_OUT", "0") in ("", "0")
            and os.environ.get("STRATA_EXL3_P2P_INLINE_HITS") != "0"
        )
        quota = os.environ.get(quota_key, "4")
        cpu = a.cpu == "on" or (a.cpu == "auto" and (
            a.family == "mimo" or a.peer_device is None or
            (peer_assist and quota != "0" and experts.probe_avx512bw() is True)))
        if a.cpu == "auto" and cpu_key in os.environ:
            cpu = os.environ[cpu_key] != "0"
        env = {"HIP_VISIBLE_DEVICES": ",".join(map(str, gpus)),
               "STRATA_EXL3_RESIDENT": a.resident, cpu_key: "1" if cpu else "0"}
    if sys.platform.startswith("linux"):
        env["GPU_PINNED_MIN_XFER_SIZE"] = os.environ.get("GPU_PINNED_MIN_XFER_SIZE", "1048576")
        env["HSA_USERPTR_FOR_PAGED_MEM"] = os.environ.get("HSA_USERPTR_FOR_PAGED_MEM", "0")
    if a.family != "mistral5":
        if os.environ.get("STRATA_EXL3_AR_GRAPH"):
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
    if getattr(a, "session_save_reclaim", False):
        args.append("--session-save-reclaim")
    for key in ("conversation_cache_min_free_mib", "memory_limit_mib", "session_min_free_mib"):
        value = getattr(a, key, None)
        if value is not None:
            if value < 0:
                raise experts.Refused(f"--{key.replace('_', '-')} must be non-negative")
            args += ["--" + key.replace("_", "-"), str(value)]
    if a.family == "mistral5":
        args += ["--max-context", str(a.max_context), "--prefill", str(a.prefill),
                 "--kv", a.kv, "--draft", a.draft,
                 "--spec", str(a.spec), "--reserve", str(a.reserve)]
        if a.cpu_experts is not None and a.cpu == "off":
            raise experts.Refused("omit --cpu-experts or use --cpu on")
        if a.peer_device is not None and (a.cpu == "on" or a.cpu_experts is not None):
            raise experts.Refused("NemoChonk CPU experts require one GPU; use --cpu auto or off for peer mode")
        if a.cpu != "auto" or a.cpu_experts is not None:
            args += ["--cpu", "on" if a.cpu == "auto" else a.cpu]
        if a.cpu_threads is not None:
            args += ["--cpu-threads", str(a.cpu_threads)]
        if a.cpu_experts is not None:
            args += ["--cpu-experts", str(a.cpu_experts)]
        if getattr(a, "kv_resident", None) is not None:
            if a.kv_resident < 0:
                raise experts.Refused("--kv-resident must be >= 0")
            args += ["--kv-resident", str(a.kv_resident)]
        if parallel is not None and parallel >= 2:
            args += ["--parallel", str(parallel)]
            if batch_mtp_opt is True:
                args += ["--batch-mtp"]
            elif batch_mtp_opt is False:
                args += ["--no-batch-mtp"]
    elif a.family == "qwen":
        for _k, _v in (
            ("STRATA_GDN_WY", "1"),
            ("STRATA_EXL3_PF_FUSE", "1"),
            ("STRATA_GDN_SPLIT", "1"),
            ("STRATA_GDN_QUAD", "2"),
            ("STRATA_QSA_FUSE", "1"),
            ("STRATA_DF2_GUMBEL", "1"),
        ):
            env[_k] = os.environ.get(_k, _v)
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
        if getattr(a, "qsa_indexer", None) is not None:
            if a.qsa_indexer < 256 or a.qsa_indexer > 16384 or (a.qsa_indexer % 4) != 0:
                raise experts.Refused("--qsa-indexer must be a multiple of 4 in 256..16384 (e.g. 2048 or 4096)")
            args += ["--qsa-indexer", str(a.qsa_indexer)]
        for cv_p in cvec_paths:
            args += ["--control-vector", str(Path(cv_p).expanduser())]
        for raw_spec in cvec_scaled:
            expanded_items = []
            for item in str(raw_spec).split(","):
                item = item.strip()
                if not item:
                    continue
                if ":" not in item:
                    raise experts.Refused(f"--control-vector-scaled expects FILE:SCALE, got {item!r}")
                fp, sc = item.rsplit(":", 1)
                if not fp:
                    raise experts.Refused(f"--control-vector-scaled expects FILE:SCALE, got {item!r}")
                expanded_items.append(f"{Path(fp).expanduser()}:{sc}")
            if expanded_items:
                args += ["--control-vector-scaled", ",".join(expanded_items)]
        if decensor:
            dec_path = str(Path(decensor).expanduser())
            args += ["--control-vector-scaled", f"{dec_path}:{decensor_strength:g}"]
            eff_cvec_mode = cvec_mode or "project"
        else:
            eff_cvec_mode = cvec_mode
        if eff_cvec_mode:
            args += ["--cvec-mode", eff_cvec_mode]
        if cvec_range is not None:
            args += ["--control-vector-layer-range", str(cvec_range[0]), str(cvec_range[1])]
        if cvec_dir:
            args += ["--cvec-dir", cvec_dir]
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
                if peer_assist or quota_key in os.environ:
                    env[quota_key] = quota
            if (a.peer_device is None and a.resident == "all" and not a.experts and not a.repack_in_memory
                    and bw_probe is False and experts.probe_avx2() is True):
                env["STRATA_QWEN_AVX2_SWZ2"] = "0" if a.repack_in_memory is False else "memory"
            if "STRATA_QWEN_AVX2_SWZ2" in os.environ:
                env["STRATA_QWEN_AVX2_SWZ2"] = os.environ["STRATA_QWEN_AVX2_SWZ2"]
        mtp_active = False
        if a.draft == "dflash2":
            validate_dflash2(a)
            args += draft_args(a)
        else:
            if a.draft == "auto-df2":
                validate_dflash2(a)
                args += ["--draft", "auto-df2", "--draft-model", str(Path(a.dflash2_dir).expanduser())]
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
        if getattr(a, "peer_p2p", None) is not None and a.family in ("qwen", "mistral5"):
            args += ["--peer-p2p", a.peer_p2p]
        if getattr(a, "peer_balance", None) is not None:
            args += ["--peer-balance", a.peer_balance]
        if getattr(a, "peer_prefill_pipe", False) and a.family == "qwen":
            args += ["--peer-prefill-pipe"]
            env["STRATA_EXL3_PREFILL_BORROW"] = os.environ.get("STRATA_EXL3_PREFILL_BORROW", "0")
        if a.family in ("qwen", "mistral5"):
            args += ["--peer-reserve-mib", str(a.peer_reserve)]
        if a.family == "qwen":
            args += ["--peer-slots", str(a.peer_slots if a.peer_slots is not None else 65535)]
        elif a.family == "mimo":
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
    if model_name is None and qwen4_moe:
        model_name = "qwen4-35b-a3b"
    if model_name is None and a.family == "mistral5":
        model_name = "nemo-chonk-nano-95b"
    reasoning_effort = getattr(a, "reasoning_effort", None)
    if reasoning_effort is None and a.family == "qwen":
        reasoning_effort = "xhigh"
    elif reasoning_effort is None and a.family == "mistral5":
        reasoning_effort = _mistral5_default_reasoning_effort(tokenizer)
    if a.family == "mistral5" and reasoning_effort not in (None, "none", "low", "high", "max"):
        raise experts.Refused(f"NemoChonk: --reasoning-effort {reasoning_effort} is unsupported; "
                              "use none, low, high or max")
    temp = getattr(a, "temperature", None)
    top_p = getattr(a, "top_p", None)
    top_k = getattr(a, "top_k", None)
    min_p = getattr(a, "min_p", None)
    if temp is not None and temp < 0:
        raise experts.Refused("--temperature must be >= 0 (0 = greedy)")
    if top_p is not None and not (0 < top_p <= 1):
        raise experts.Refused("--top-p must satisfy 0 < top_p <= 1")
    min_top_k = 0 if a.family == "mistral5" else 1
    if top_k is not None and not (min_top_k <= top_k <= 64):
        raise experts.Refused(f"--top-k must be an integer in {min_top_k}..64")
    if min_p is not None and not (0 <= min_p <= 1):
        raise experts.Refused("--min-p must satisfy 0 <= min_p <= 1")
    sampling = {}
    if a.family in ("qwen", "mistral5"):
        mistral5 = a.family == "mistral5"
        eff_temp = 1.0 if temp is None else float(temp)
        sampling["temperature"] = eff_temp
        if eff_temp > 0 or top_p is not None:
            sampling["top_p"] = (1.0 if mistral5 else 0.95) if top_p is None else float(top_p)
        if eff_temp > 0 or top_k is not None:
            sampling["top_k"] = (0 if mistral5 else 20) if top_k is None else int(top_k)
        if mistral5 and (eff_temp > 0 or min_p is not None):
            sampling["min_p"] = 0.005 if min_p is None else float(min_p)
    else:
        if temp is not None:
            sampling["temperature"] = float(temp)
        if top_p is not None:
            sampling["top_p"] = float(top_p)
        if top_k is not None:
            sampling["top_k"] = int(top_k)
        if min_p is not None:
            sampling["min_p"] = float(min_p)
    reasoning_preserve = getattr(a, "reasoning_preserve", None)
    if reasoning_preserve is None and a.family == "mistral5":
        reasoning_preserve = "off"
    return {"exe": str(Path(a.engine_bin).expanduser().resolve()), "cwd": str(ROOT),
            "backend": "hip", "gpu": gpus, "tokenizer": str(tokenizer),
            "lib_dirs": _default_rocm_lib_dirs(),
            **({"reasoning_effort": reasoning_effort} if reasoning_effort is not None else {}),
            **({"reasoning_preserve": reasoning_preserve == "on"}
               if reasoning_preserve else {}),
            **({"sampling": sampling} if sampling else {}),
            **({"reasoning_close_retry": True, "tool_call_recovery": True} if qwen4_moe else {}),
            **({"parallel": parallel} if (parallel is not None and parallel >= 2) else {}),
            **({"model_name": model_name} if model_name else {}),
            **({"log": str(engine_log.expanduser().resolve())} if engine_log else {}),
            **({"vision": vision} if vision else {}),
            **({"arch": "mimo_v2"} if a.family == "mimo" else
               ({"arch": "mistral5"} if a.family == "mistral5" else {})), "env": env, "args": args}


def main(argv=None):
    p = parser()
    a, server_args = p.parse_known_args(argv)
    try:
        if a.family == "mistral5":
            alternatives = {
                "--layer-split": "--gpu 0,1 --peer-device 1",
                "--no-draft": "--spec 0", "--draft-model": "--draft mtp",
                "--prefill-batch": "--prefill 512", "--peer": "--peer-device 1",
                "--expert-adapt": None, "--no-expert-adapt": None,
                "--expert-arena": None, "--no-expert-arena": None,
            }
            for arg in server_args:
                flag = arg.split("=", 1)[0]
                if flag in alternatives:
                    replacement = alternatives[flag]
                    hint = f"use {replacement}" if replacement else "omit this Hy4 option"
                    raise experts.Refused(f"NemoChonk: {flag} is not supported; {hint}")
                if flag == "--slot-save-path" and (a.parallel or 1) > 1:
                    raise experts.Refused("NemoChonk: --slot-save-path requires --parallel 1")
        if not a.dry_run:
            try:
                import regex as _regex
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
