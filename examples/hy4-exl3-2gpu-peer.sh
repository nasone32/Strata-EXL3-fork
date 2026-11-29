#!/usr/bin/env bash
# Portable sample launcher: Tencent Hy4-Flash EXL3 on 2 GPUs (primary + peer + profile-seeded --expert-adapt + GPU DFly2).
#
# Usage:
#   ./examples/hy4-exl3-2gpu-peer.sh --model-dir /path/to/hy4-flash-exl3
#   ./examples/hy4-exl3-2gpu-peer.sh --model-dir /path/to/hy4-flash-exl3 --max-context 524288
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
exec "$ROOT/run-hy4-peer.sh" "$@"
