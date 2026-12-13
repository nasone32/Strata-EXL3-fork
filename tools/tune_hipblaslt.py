#!/usr/bin/env python3
"""One-command hipBLASLt prefill GEMM calibration for AMD ROCm GPUs.

Finds (or builds) the C++ `tune_hipblaslt` benchmark, benchmarks the prefill GEMM
shapes for the selected model preset(s) on your AMD GPU + installed hipBLASLt,
and atomically writes the resulting tuning table to:
  - ~/.cache/strata/hipblaslt/<arch>-hipblaslt-<version>.txt   (default)
  - tools/hip/<arch>-hipblaslt-<version>.txt                   (--write-repo)
  - PATH                                                       (--out PATH)

Standalone stdlib-only Python CLI (no PyTorch or third-party packages required).
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import os
from pathlib import Path
import shlex
import statistics
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
PRESETS = ("all", "qwen", "qwen4", "qwen38", "mimo")
TUNER_NAME = "tune_hipblaslt.exe" if os.name == "nt" else "tune_hipblaslt"
TUNER_SEARCH_DIRS = (
    "build-qwen4-exl3-hip",
    "build-hip-exl3",
    "build-qwen-exl3-hip",
    "engine",
    "build-hip",
)
CMAKE_BUILD_DIRS = (
    "build-qwen4-exl3-hip",
    "build-hip-exl3",
    "build-qwen-exl3-hip",
    "build-hip",
)

RowKey = tuple[int, int, int, int, int]  # (0=bf16 / 1=f16, n, k, ldy, t)


def cache_dir() -> Path:
    base = os.environ.get("XDG_CACHE_HOME")
    root = Path(base).expanduser() if base else (Path.home() / ".cache")
    return root / "strata" / "hipblaslt"


def default_output_path(arch: str, version: int | str, *, write_repo: bool = False,
                        out: str | Path | None = None, root: Path = ROOT) -> Path:
    if out:
        return Path(out).expanduser()
    filename = f"{arch}-hipblaslt-{version}.txt"
    if write_repo:
        return root / "tools" / "hip" / filename
    return cache_dir() / filename


def parse_meta_line(line: str) -> dict[str, object] | None:
    if not line.startswith("meta "):
        return None
    kv = dict(tok.split("=", 1) for tok in line.split()[1:] if "=" in tok)
    arch = kv.get("device_arch")
    ver_s = kv.get("hipblaslt_version")
    if not arch or not ver_s:
        return None
    try:
        out: dict[str, object] = {"arch": arch, "version": int(ver_s)}
        if "device" in kv:
            out["device"] = int(kv["device"])
        if "total_shapes" in kv:
            out["total_shapes"] = int(kv["total_shapes"])
        if "hip_runtime_version" in kv:
            out["hip_runtime_version"] = int(kv["hip_runtime_version"])
        return out
    except ValueError:
        return None


def parse_lt_best_line(line: str) -> dict[str, object] | None:
    if not line.startswith("lt_best "):
        return None
    kv = dict(tok.split("=", 1) for tok in line.split()[1:] if "=" in tok)
    try:
        dtype = kv["dtype"]
        if dtype not in ("bf16", "f16"):
            return None
        spd_s = kv["speedup_vs_blas"].rstrip("xX")
        return {
            "dtype": dtype,
            "t": int(kv["T"]),
            "n": int(kv["N"]),
            "k": int(kv["K"]),
            "ldy": int(kv["ldy"]),
            "solution_id": int(kv["solution_id"]),
            "mean_ms": float(kv["mean_ms"]),
            "speedup": float(spd_s),
        }
    except (KeyError, ValueError):
        return None


def parse_lt_unsupported_line(line: str) -> dict[str, object] | None:
    """Parse a shape-level lt_unsupported line (ignoring per-candidate lines)."""
    if not line.startswith("lt_unsupported "):
        return None
    kv = dict(tok.split("=", 1) for tok in line.split()[1:] if "=" in tok)
    if "heuristic_index" in kv:
        return None
    try:
        dtype = kv["dtype"]
        if dtype not in ("bf16", "f16"):
            return None
        return {
            "dtype": dtype,
            "t": int(kv["T"]),
            "n": int(kv["N"]),
            "k": int(kv["K"]),
            "ldy": int(kv["ldy"]),
            "status": kv.get("status", "unsupported"),
        }
    except (KeyError, ValueError):
        return None


def row_key(dtype: str, n: int, k: int, ldy: int, t: int) -> RowKey:
    return (0 if dtype == "bf16" else 1, n, k, ldy, t)


def parse_tuning_table(text: str) -> tuple[str, int, dict[RowKey, int]] | None:
    arch: str | None = None
    version: int | None = None
    rows: dict[RowKey, int] = {}
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if arch is None:
            if len(parts) != 3 or parts[0] != "STRATA_HIPBLASLT_TUNING_V1":
                return None
            try:
                version = int(parts[2])
            except ValueError:
                return None
            arch = parts[1]
            continue
        if len(parts) != 6 or parts[0] not in ("bf16", "f16"):
            continue
        try:
            n, k, ldy, t, sol = (int(x) for x in parts[1:])
        except ValueError:
            continue
        if n <= 0 or k <= 0 or ldy < n or t <= 0 or sol < 0:
            continue
        rows[row_key(parts[0], n, k, ldy, t)] = sol
    if arch is None or version is None:
        return None
    return arch, version, rows


def format_tuning_table(arch: str, version: int, rows: dict[RowKey, int], *,
                        comment: str | None = None) -> str:
    """Format a canonical tuning table (bf16 before f16, sorted by n, k, ldy, t).

    Keeps exactly one leading comment line so STRATA_HIPBLASLT_TUNING_V1 stays
    on line 2 (matching both C++ TuningTable::load and setup.py's 2-line check).
    """
    header_comment = comment or "# solution IDs are scoped to this hipBLASLt version and device architecture"
    if not header_comment.startswith("#"):
        header_comment = "# " + header_comment
    lines = [header_comment, f"STRATA_HIPBLASLT_TUNING_V1 {arch} {version}"]
    for key in sorted(rows):
        dord, n, k, ldy, t = key
        dtype = "bf16" if dord == 0 else "f16"
        lines.append(f"{dtype} {n} {k} {ldy} {t} {rows[key]}")
    return "\n".join(lines) + "\n"


def merge_tables(arch: str, version: int, new_rows: dict[RowKey, int],
                 existing_path: Path | None = None,
                 tuned_keys: set[RowKey] | None = None) -> tuple[dict[RowKey, int], int]:
    """Merge newly tuned rows onto an existing table if arch+version match.

    Returns (merged_rows, preserved_count).
    """
    merged: dict[RowKey, int] = {}
    preserved = 0
    if existing_path is not None and existing_path.is_file():
        try:
            parsed = parse_tuning_table(existing_path.read_text(encoding="utf-8"))
        except OSError:
            parsed = None
        if parsed is not None:
            f_arch, f_ver, old_rows = parsed
            if f_arch == arch and f_ver == version:
                drop = set(tuned_keys or ()) | set(new_rows)
                for k, v in old_rows.items():
                    if k not in drop:
                        merged[k] = v
                        preserved += 1
    merged.update(new_rows)
    return merged, preserved


def write_table_atomic(dest: Path, text: str) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=dest.parent,
            prefix=f".{dest.name}.",
            suffix=".tmp",
            delete=False,
        ) as fh:
            tmp_path = fh.name
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, dest)
        tmp_path = None
    finally:
        if tmp_path is not None:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass


def find_tuner_bin(explicit: str | Path | None = None, *, root: Path = ROOT,
                   allow_build: bool = True) -> tuple[Path, list[str] | None]:
    """Locate `tune_hipblaslt`, building it if a configured CMake dir exists.

    Returns (binary_path, build_cmd_if_needed_for_dry_run).
    """
    if explicit:
        cand = Path(explicit).expanduser()
        if allow_build and not (cand.is_file() and os.access(cand, os.X_OK)):
            raise FileNotFoundError(f"--tuner-bin is not an executable file: {cand}")
        return cand, None

    for rel in TUNER_SEARCH_DIRS:
        cand = root / rel / TUNER_NAME
        if cand.is_file() and os.access(cand, os.X_OK):
            return cand, None

    for rel in CMAKE_BUILD_DIRS:
        bdir = root / rel
        if (bdir / "CMakeCache.txt").is_file():
            build_cmd = ["cmake", "--build", str(bdir), "--target", "tune_hipblaslt", "-j4"]
            cand = bdir / TUNER_NAME
            if not allow_build:
                return cand, build_cmd
            print(f"[tune-hipblaslt] building tune_hipblaslt in {bdir} ...", flush=True)
            subprocess.run(build_cmd, check=True)
            if not (cand.is_file() and os.access(cand, os.X_OK)):
                raise FileNotFoundError(f"build succeeded but binary not found: {cand}")
            return cand, None

    if not allow_build:
        return root / TUNER_SEARCH_DIRS[0] / TUNER_NAME, None

    searched = ", ".join(str(root / rel / TUNER_NAME) for rel in TUNER_SEARCH_DIRS)
    raise FileNotFoundError(
        f"tune_hipblaslt binary not found (checked: {searched}) and no configured CMake build dir found.\n"
        "Configure a HIP build first (e.g. docs/AI_SETUP_EXL3_AMD.md) or pass --tuner-bin PATH."
    )


def build_tuner_cmd(tuner_bin: Path, *, preset: str, device: int,
                    tuning_out: Path | None = None,
                    reps: int | None = None, warmups: int | None = None,
                    workspace_mib: int | None = None) -> list[str]:
    cmd = [str(tuner_bin), "--device", str(device), "--preset", preset]
    if reps is not None:
        cmd += ["--reps", str(reps)]
    if warmups is not None:
        cmd += ["--warmups", str(warmups)]
    if workspace_mib is not None:
        cmd += ["--workspace-mib", str(workspace_mib)]
    if tuning_out is not None:
        cmd += ["--tuning-out", str(tuning_out)]
    return cmd


def summarize_results(results: list[dict[str, object]]) -> dict[str, object]:
    speedups = [float(r["speedup"]) for r in results if float(r["speedup"]) > 0.0]
    if not speedups:
        return {"count": len(results), "median_speedup": None, "max_speedup": None, "max_shape": None}
    best = max(results, key=lambda r: float(r["speedup"]))
    return {
        "count": len(results),
        "median_speedup": statistics.median(speedups),
        "max_speedup": float(best["speedup"]),
        "max_shape": best,
    }


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Calibrate hipBLASLt prefill GEMM kernels for your AMD GPU and ROCm version."
    )
    p.add_argument("--preset", choices=PRESETS, default="all",
                   help="model shape preset to calibrate (default: all)")
    p.add_argument("--gpu", "--device", dest="device", type=int, default=0,
                   help="HIP device ordinal to calibrate on (default: 0)")
    p.add_argument("--out", type=Path, default=None,
                   help="explicit output path for the tuning table")
    p.add_argument("--write-repo", action="store_true",
                   help="write directly to tools/hip/<arch>-hipblaslt-<version>.txt instead of ~/.cache/strata/hipblaslt/")
    p.add_argument("--merge", dest="merge", action="store_true", default=True,
                   help="preserve untouched rows from an existing target table with matching arch+version (default)")
    p.add_argument("--no-merge", dest="merge", action="store_false",
                   help="overwrite the target table without merging existing rows")
    p.add_argument("--tuner-bin", type=Path, default=None,
                   help="path to the compiled tune_hipblaslt binary (auto-detected if omitted)")
    p.add_argument("--reps", type=int, default=None,
                   help="timed repetitions per candidate passed to tune_hipblaslt (default: 3)")
    p.add_argument("--warmups", type=int, default=None,
                   help="warmup launches per candidate passed to tune_hipblaslt (default: 2)")
    p.add_argument("--workspace-mib", type=int, default=None,
                   help="hipBLASLt workspace cap in MiB (default: 32)")
    p.add_argument("--dry-run", action="store_true",
                   help="print the resolved tuner command and output path without running")
    return p


def main(argv: list[str] | None = None, *, root: Path = ROOT) -> int:
    p = parser()
    args = p.parse_args(argv)

    if args.device < 0:
        p.error("--gpu/--device must be >= 0")
    if args.out and args.write_repo:
        p.error("--out and --write-repo cannot be used together")
    if args.reps is not None and args.reps < 1:
        p.error("--reps must be >= 1")
    if args.warmups is not None and args.warmups < 0:
        p.error("--warmups must be >= 0")
    if args.workspace_mib is not None and args.workspace_mib < 0:
        p.error("--workspace-mib must be >= 0")

    try:
        tuner_bin, build_cmd = find_tuner_bin(args.tuner_bin, root=root, allow_build=not args.dry_run)
    except (FileNotFoundError, subprocess.CalledProcessError) as exc:
        print(f"[tune-hipblaslt] error: {exc}", file=sys.stderr)
        return 2

    if args.dry_run:
        dest_preview = default_output_path("<arch>", "<version>", write_repo=args.write_repo,
                                           out=args.out, root=root)
        cmd = build_tuner_cmd(tuner_bin, preset=args.preset, device=args.device,
                              tuning_out=dest_preview, reps=args.reps, warmups=args.warmups,
                              workspace_mib=args.workspace_mib)
        if build_cmd:
            print(f"[dry-run] build: {shlex.join(build_cmd)}")
        print(f"[dry-run] command: {shlex.join(cmd)}")
        print(f"[dry-run] output: {dest_preview}")
        print(f"[dry-run] merge: {'on' if args.merge else 'off'}")
        return 0

    t0 = time.monotonic()
    meta: dict[str, object] | None = None
    results: list[dict[str, object]] = []
    unsupported: list[dict[str, object]] = []
    tuned_keys: set[RowKey] = set()
    new_rows: dict[RowKey, int] = {}

    with tempfile.TemporaryDirectory(prefix="strata-lt-tune-") as tmp:
        raw_out = Path(tmp) / "raw-table.txt"
        cmd = build_tuner_cmd(tuner_bin, preset=args.preset, device=args.device,
                              tuning_out=raw_out, reps=args.reps, warmups=args.warmups,
                              workspace_mib=args.workspace_mib)
        print(f"[tune-hipblaslt] running: {shlex.join(cmd)}", flush=True)
        with subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        ) as proc:
            assert proc.stdout is not None and proc.stderr is not None
            done = 0
            total: int | None = None
            for line in proc.stdout:
                s = line.strip()
                m = parse_meta_line(s)
                if m is not None:
                    meta = m
                    total = int(m["total_shapes"]) if "total_shapes" in m else None
                    tot_s = f" ({total} shapes)" if total is not None else ""
                    print(
                        f"[tune-hipblaslt] GPU: {m['arch']} (device {m.get('device', args.device)}), "
                        f"hipBLASLt: {m['version']}, preset: {args.preset}{tot_s}",
                        flush=True,
                    )
                    continue
                b = parse_lt_best_line(s)
                if b is not None:
                    done += 1
                    results.append(b)
                    k = row_key(str(b["dtype"]), int(b["n"]), int(b["k"]), int(b["ldy"]), int(b["t"]))
                    tuned_keys.add(k)
                    new_rows[k] = int(b["solution_id"])
                    prog = f"{done:3d}/{total}" if total is not None else f"{done:3d}"
                    print(
                        f"  [{prog}] {str(b['dtype']):4s} N={int(b['n']):5d} K={int(b['k']):5d} "
                        f"ldy={int(b['ldy']):5d} T={int(b['t']):5d} -> sol={int(b['solution_id']):4d} "
                        f"{float(b['mean_ms']):7.3f} ms ({float(b['speedup']):5.2f}x vs hipBLAS)",
                        flush=True,
                    )
                    continue
                u = parse_lt_unsupported_line(s)
                if u is not None:
                    done += 1
                    unsupported.append(u)
                    k = row_key(str(u["dtype"]), int(u["n"]), int(u["k"]), int(u["ldy"]), int(u["t"]))
                    tuned_keys.add(k)
                    prog = f"{done:3d}/{total}" if total is not None else f"{done:3d}"
                    print(
                        f"  [{prog}] {str(u['dtype']):4s} N={int(u['n']):5d} K={int(u['k']):5d} "
                        f"ldy={int(u['ldy']):5d} T={int(u['t']):5d} -> unsupported ({u['status']})",
                        flush=True,
                    )
            stderr_text = proc.stderr.read()
            rc = proc.wait()
        if rc != 0:
            if stderr_text:
                print(stderr_text, file=sys.stderr, end="" if stderr_text.endswith("\n") else "\n")
            print(f"[tune-hipblaslt] tuner exited with code {rc}", file=sys.stderr)
            return rc

        # Also trust raw_out for exact arch/version/rows if stdout meta was somehow missing.
        if raw_out.is_file():
            parsed_raw = parse_tuning_table(raw_out.read_text(encoding="utf-8"))
            if parsed_raw is not None:
                raw_arch, raw_ver, raw_rows = parsed_raw
                if meta is None:
                    meta = {"arch": raw_arch, "version": raw_ver}
                if not new_rows:
                    new_rows = raw_rows

    if meta is None:
        print("[tune-hipblaslt] error: could not determine GPU arch / hipBLASLt version from tuner output",
              file=sys.stderr)
        return 2

    arch = str(meta["arch"])
    version = int(meta["version"])
    dest = default_output_path(arch, version, write_repo=args.write_repo, out=args.out, root=root)
    merged_rows, preserved = merge_tables(
        arch,
        version,
        new_rows,
        existing_path=dest if args.merge else None,
        tuned_keys=tuned_keys,
    )
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    comment = (
        f"# generated by tools/tune_hipblaslt.py (preset={args.preset}, device={args.device}, "
        f"date={stamp}; scoped to this hipBLASLt version and arch)"
    )
    table_text = format_tuning_table(arch, version, merged_rows, comment=comment)
    write_table_atomic(dest, table_text)

    elapsed = time.monotonic() - t0
    summary = summarize_results(results)
    print("", flush=True)
    print(f"[tune-hipblaslt] wrote {dest}", flush=True)
    merge_note = f", preserved {preserved} existing" if preserved else ""
    unsup_note = f", {len(unsupported)} unsupported" if unsupported else ""
    print(
        f"[tune-hipblaslt] rows: {len(merged_rows)} total ({len(new_rows)} calibrated{unsup_note}{merge_note}) "
        f"in {elapsed:.1f}s",
        flush=True,
    )
    if summary["median_speedup"] is not None:
        ms = summary["max_shape"]
        assert isinstance(ms, dict)
        print(
            f"[tune-hipblaslt] speedup vs hipblasGemmEx: median {float(summary['median_speedup']):.2f}x, "
            f"max {float(summary['max_speedup']):.2f}x "
            f"({ms['dtype']} N={ms['n']} K={ms['k']} ldy={ms['ldy']} T={ms['t']})",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
