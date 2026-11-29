#!/usr/bin/env bash
# Portable sample launcher: Qwen3.8-Flash-Next EXL3 (3.05 or 4.05 bpw) on 1 GPU + CPU help.
# All RDNA3/RDNA4 kernel & prefill optimizations are enabled automatically by the engine.
#
# Usage:
#   ./examples/qwen-exl3-1gpu.sh --model-dir /path/to/qwen-exl3 [--mtp-dir /path/to/mtp/rt]
#   ./examples/qwen-exl3-1gpu.sh --model-dir /path/to/qwen-exl3 --draft dflash2 --dflash2-dir /path/to/dflash2-exl3
#   ./examples/qwen-exl3-1gpu.sh --model-dir /path/to/qwen-exl3 --experts /path/to/qwen.strata-experts.json
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
exec "$ROOT/run-peer.sh" --gpu 0 --cpu on --reserve 768 "$@"
