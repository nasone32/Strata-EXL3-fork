#!/usr/bin/env bash
# Portable sample launcher: Qwen4-35B-A3B EXL3 (3.05 or 4.5 bpw) on 2 GPUs (primary + overflow peer).
# - Put the GPU on the fastest PCIe slot (e.g. x16) first in --gpu, and the slower slot as --peer-device 1.
# - Peer GPU 1 receives ONLY the cold experts that do not fit on primary GPU 0, with automatic BAR1 P2P.
# - Automatically keeps 0 GiB expert RAM arena when primary + peer VRAM hold all routed experts.
# - Automatically extracts the bundled EXL3 MTP drafter on first launch (--spec 3 default; pass --spec N to tune).
# - Optional experimental 2-GPU chunk pipeline prefill: append --peer-prefill-pipe
#
# Usage:
#   ./examples/qwen4-35b-exl3-2gpu-peer.sh --model-dir /path/to/Qwen4-35B-A3B-EXL3-4.5bpw
#   ./examples/qwen4-35b-exl3-2gpu-peer.sh --model-dir /path/to/Qwen4-35B-A3B-EXL3-4.5bpw --peer-prefill-pipe
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
exec "$ROOT/run-peer.sh" --gpu 0,1 --peer-device 1 --cpu off --reserve 512 --peer-reserve 1700 "$@"
