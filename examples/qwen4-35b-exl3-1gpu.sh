#!/usr/bin/env bash
# Portable sample launcher: Qwen4-35B-A3B EXL3 (3.05 or 4.5 bpw) on 1 GPU.
# - Automatically keeps 100% of experts in VRAM (0 GiB RAM arena) when they fit within --reserve
#   (e.g. 3.05 bpw on a 24 GB GPU), or offloads overflow experts to fast Band-8/Swz2 RAM automatically.
# - Automatically extracts the bundled EXL3 MTP drafter on first launch (--spec 3 default; pass --spec N to tune).
# - Automatically streams QSA KV from RAM (--kv-resident 131072) if --max-context exceeds VRAM.
# - Pass --reserve 1700 if GPU 0 drives a desktop monitor (512 MiB default is for a headless GPU).
#
# Usage:
#   ./examples/qwen4-35b-exl3-1gpu.sh --model-dir /path/to/Qwen4-35B-A3B-EXL3-3.05bpw
#   ./examples/qwen4-35b-exl3-1gpu.sh --model-dir /path/to/Qwen4-35B-A3B-EXL3-4.5bpw --max-context 1048576 --kv fp16
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
exec "$ROOT/run-peer.sh" --gpu 0 --cpu auto --reserve 512 "$@"
