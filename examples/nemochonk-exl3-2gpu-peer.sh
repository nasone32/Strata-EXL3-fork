#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
exec "$ROOT/run-peer.sh" --family mistral5 --gpu 0,1 --peer-device 1 --peer-p2p auto \
    --reserve 640 --peer-reserve 1700 --max-context 65536 --prefill 4096 \
    --kv q8_0 --draft mtp --spec 2 --reasoning-preserve off "$@"
