#!/usr/bin/env bash
# Tencent Hy4-Flash EXL3 on two GPUs (main GPU 0 + peer GPU 1 + online --expert-adapt + Band-8 RAM arena + GPU DFly2).
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PYTHON="${STRATA_HY4_PYTHON:-${STRATA_EXL3_PYTHON:-$ROOT/.venv/bin/python}}"
[[ -x "$PYTHON" ]] || PYTHON=python3
exec "$PYTHON" "$ROOT/tools/serve_hy4.py" --gpu 0 --peer 1 "$@"
