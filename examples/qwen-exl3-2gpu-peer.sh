#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
exec "$ROOT/run-peer.sh" --gpu 0,1 --peer-device 1 --cpu auto --reserve 640 --peer-reserve 1700 "$@"
