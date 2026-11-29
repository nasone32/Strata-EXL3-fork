#!/usr/bin/env bash
# Portable sample launcher: Tencent Hy4-Flash EXL3 on 1 GPU (profile-seeded --expert-adapt + Band-8 CPU help + GPU DFly2).
#
# Usage:
#   ./examples/hy4-exl3-1gpu.sh --model-dir /path/to/hy4-flash-exl3
#   ./examples/hy4-exl3-1gpu.sh --model-dir /path/to/hy4-flash-exl3 --max-context 131072
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
exec "$ROOT/run-hy4.sh" "$@"
