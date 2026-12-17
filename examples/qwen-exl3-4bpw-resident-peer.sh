#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"

if [ -z "${STRATA_EXL3_MODEL:-}" ] && ! printf '%s\n' "$@" | grep -q -- '--model-dir'; then
    echo "qwen-exl3-4bpw-resident-peer.sh: set STRATA_EXL3_MODEL to the 4.05 bpw EXL3 model" \
         "directory, or pass --model-dir DIR" >&2
    exit 2
fi

export STRATA_EXL3_PEER_DEVICE_OUT="${STRATA_EXL3_PEER_DEVICE_OUT:-0}"
export STRATA_EXL3_PEER_OUTPUT_FUSED="${STRATA_EXL3_PEER_OUTPUT_FUSED:-0}"
export STRATA_EXL3_PEER_ADAPT="${STRATA_EXL3_PEER_ADAPT:-0}"

ROCM_LIB="${STRATA_ROCM_LIB:-/opt/rocm/lib}"
if [ -d "$ROCM_LIB" ]; then
    export LD_LIBRARY_PATH="$ROCM_LIB${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi

exec "$ROOT/run-peer-4bpw.sh" \
    --expert-cache auto \
    --gpu 0,1 --peer-device 1 --cpu off --resident peer \
    --max-context 250000 --prefill 8192 \
    --reserve 768 --peer-reserve 2048 \
    --spec 4 "$@"
