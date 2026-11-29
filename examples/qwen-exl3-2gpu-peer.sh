#!/usr/bin/env bash
# Portable sample launcher: Qwen3.8-Flash-Next EXL3 (3.05 or 4.05 bpw) on 2 GPUs (primary + peer).
# All RDNA3/RDNA4 kernel & prefill optimizations are enabled automatically by the engine.
#
# Usage:
#   ./examples/qwen-exl3-2gpu-peer.sh --model-dir /path/to/qwen-exl3 [--mtp-dir /path/to/mtp/rt]
#   ./examples/qwen-exl3-2gpu-peer.sh --model-dir /path/to/qwen-exl3 --draft dflash2 --dflash2-dir /path/to/dflash2-exl3
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
exec "$ROOT/run-peer.sh" --gpu 0,1 --peer-device 1 --cpu off --reserve 768 --peer-reserve 2048 "$@"
