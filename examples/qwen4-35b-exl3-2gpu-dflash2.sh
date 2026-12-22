#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export STRATA_EXL3_PEER_DEVICE_OUT="${STRATA_EXL3_PEER_DEVICE_OUT:-0}"
export STRATA_EXL3_VERIFY_HITS="${STRATA_EXL3_VERIFY_HITS:-0}"
exec "$ROOT/qwen4-35b-exl3-2gpu-peer.sh" \
    --draft dflash2 --spec 6 --max-context 65536 --prefill 8192 \
    --peer-p2p auto --peer-balance auto --reasoning-effort xhigh \
    --temperature 0 --host 127.0.0.1 --port 8085 "$@"
