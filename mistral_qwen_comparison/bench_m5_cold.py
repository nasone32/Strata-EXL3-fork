"""NemoChonk single-GPU sweep. Same warm-up and EOS checks as bench_launch."""
import argparse
import re
from pathlib import Path

from bench_launch import bench, report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--models", type=Path, default=Path.home() / "models")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--case", choices=("nemo-1-tg16", "nemo-1-tg"), default="nemo-1-tg16")
    parser.add_argument("settings", nargs="+", help="off, auto, bw:threads:experts or avx2:threads:experts")
    args = parser.parse_args()
    root = args.out
    for setting in args.settings:
        args.cpu_experts = args.cpu_isa = None
        if setting == "off":
            args.cpu_experts = 0
        elif setting != "auto":
            if not re.fullmatch(r"(bw|avx2):[1-9]\d*:[1-9]\d*", setting):
                parser.error(f"invalid setting {setting}")
            args.cpu_isa, args.cpu_threads, args.cpu_experts = setting.split(":")
        args.out = root / setting.replace(":", "_")
        args.out.mkdir(exist_ok=True, parents=True)
        print(setting, flush=True)
        bench(args, args.case)
        report(args.out)
        log = (args.out / f"{args.case}.log").read_text()
        if args.cpu_experts:
            isa = "AVX2" if args.cpu_isa == "avx2" else "AVX-512BW"
            if f"M5CPU {isa} " not in log or not re.search(r"M5CPU routes=[1-9]", log):
                raise RuntimeError(f"No {isa} work recorded in {args.out}")
        if re.search(r"fallbacks=[1-9]", log):
            raise RuntimeError(f"Cache fallback in {args.out}")


if __name__ == "__main__":
    main()
