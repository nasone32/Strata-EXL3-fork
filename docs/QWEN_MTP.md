# Optional Qwen draft model

Qwen runs without a drafter. The release benchmarks use an MTP runtime and a
four-token draft window; do not expect those decode rates from a no-drafter run.
This is separate from repacking EXL3 experts.

If you already have a matching Strata MTP runtime, pass its directory:

```sh
./run-peer.sh --model-dir /path/to/qwen-exl3 --mtp-dir /path/to/mtp/rt --spec 4
```

The directory contains `experts.bin`, `dense.bin`, `dense.txt`, and `draft_vocab.bin`
(the exact same `mtp/rt` folder created by upstream GGUF Strata's `setup.py`, so an
existing `Strata-data/mtp/rt` folder can be reused directly). Do not pass the EXL3
model's quantized `mtp.layers.0` weights as a runtime directory.

To build a fresh MTP runtime without running GGUF `setup.py`, use the tools in `tools/`.
This downloads only the 31 BF16 `mtp.*` draft tensors (~4.9 GB) from the original Qwen
checkpoint, **not** the whole BF16 checkpoint (~6 GB temporary disk space while packing,
~0.8 GB final `rt/` folder). Ask before downloading on somebody else's machine.

Activate `.venv` (`numpy` is already in `tools/exl3/requirements.txt`). After building
the CMake `strata` target, `tools/_paths.py` discovers the pinned `llama.cpp/gguf-py`
from `build*/_deps/strata_llamacpp-src/gguf-py` automatically (or set
`export STRATA_GGUF_PY=/path/to/llama.cpp/gguf-py` if you passed a custom checkout):

```sh
python tools/mtp_fetch.py fetch --out /path/to/mtp
python tools/mtp_fetch.py verify --out /path/to/mtp
python tools/mtp_pack.py --src /path/to/mtp --experts q2_0 --out /path/to/mtp/mtp-q2_0.gguf
python tools/mtp_rt.py --gguf /path/to/mtp/mtp-q2_0.gguf --out /path/to/mtp/rt
cp -n data/draft_vocab.bin /path/to/mtp/rt/draft_vocab.bin
```

Fetching checks HTTP ranges and tensor checksums. Keep a failed download for
resume rather than deleting the whole directory. The runtime builder above uses
Q2_0 draft experts; changing the draft format or `--spec` changes the performance
comparison. CPU and GPU settings for the **main EXL3 model** are still selected by
the normal launcher.
