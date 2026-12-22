#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
unset STRATA_EXL3_PEER_DEVICE
exec "$ROOT/run-peer.sh" --family mistral5 --gpu 0 --reserve 640 --cpu auto \
    --max-context 65536 --prefill 4096 --kv q8_0 --draft mtp --spec 2 \
    --reasoning-preserve off "$@"
