<p align="center">
  <img src="docs/media/exl3-logo.png" width="520" alt="Strata EXL3 AMD">
</p>

# Strata EXL3

Run **Qwen4-35B-A3B EXL3**, **Qwen3.8-Flash-Next EXL3**, **NemoChonk Nano 95B-A7B EXL3** and **Tencent Hy4-Flash EXL3**
on a PC using one or two AMD graphics cards plus system RAM. Includes a browser chat UI
and an OpenAI- and Anthropic-compatible HTTP API on port `8085`.

**Running NemoChonk Nano 95B-A7B?** Read the [NemoChonk section](#nemochonk)
before copying a Qwen command. It uses the same launcher and HIP build as
Qwen3.8, with a different tokenizer, slot limit and set of supported flags.

This is [nasone32's fork](https://github.com/nasone32/Strata-EXL3-fork) of
[Strata](https://github.com/Niko1221/Strata), building on
[Ryutaku's EXL3 integration](https://github.com/Ryutaku/Strata).
The original upstream introduction is in [docs/UPSTREAM_README.md](docs/UPSTREAM_README.md).

**Hardware support & validation:**
- **Measured here:** Linux, ROCm/HIP (`core-7.14`), Ryzen 9 7950X (AVX-512), 96 GB DDR5 RAM,
  on **1× and 2× Radeon RX 7900 XTX (`gfx1100`)**.
- **Compile & ISA support:** All wave32 **RDNA3 / RDNA3.5** (`gfx1100`, `gfx1101`, `gfx1102`,
  `gfx1103`, `gfx1150`, `gfx1151`) and **RDNA4** (`gfx1200` RX 9060 XT, `gfx1201` RX 9070 /
  9070 XT / AI PRO R9700) GPUs, including 8–16 GB cards. RDNA4 and smaller-VRAM cards use the
  same wave32 `fdot2` and `16x16x16` WMMA paths (`__builtin_amdgcn_wmma_f32_16x16x16_*_gfx12`
  on `gfx12`); community benchmark reports on RDNA4 hardware are welcome.
- **Windows AMD HIP:** see the [experimental native EXL3 setup](docs/AI_SETUP_EXL3_WINDOWS.md)
  for Qwen4-35B-A3B, Qwen3.8-Flash-Next and Hy4-Flash; MiMo is Linux-only.
  CUDA, Metal, and SYCL are not validated for this fork's EXL3 additions.

---

## Supported Models & Drafters

Download each checkpoint into its own directory. Do not mix shards, n-gram tables,
or `config.json` files from different downloads.

| Model / Drafter | Tested EXL3 Checkpoint | Notes |
| --- | --- | --- |
| **NemoChonk Nano 95B-A7B Preview** | [Turboderp EXL3 3.12 bpw](https://huggingface.co/turboderp/NemoChonk-Nano-95B-A7B-Preview-exl3/tree/sc_3.12bpw) | [NemoChonk setup](#nemochonk) · bundled MTP and Tekken tokenizer · Linux wave32 HIP |
| **Qwen4-35B-A3B** | [`ProCreations/Qwen4-35B-A3B-EXL3-3.05bpw`](https://huggingface.co/ProCreations/Qwen4-35B-A3B-EXL3-3.05bpw) | `3.19 bpw` overall (~11.5 GiB routed experts + 15.7 GB 128-D PLE n-gram table); **includes bundled EXL3 MTP & tokenizer** (fits 100% of experts in 1× 24 GB VRAM!) |
| **Qwen4-35B-A3B** | [`ProCreations/Qwen4-35B-A3B-EXL3-4.5bpw`](https://huggingface.co/ProCreations/Qwen4-35B-A3B-EXL3-4.5bpw) | `4.62 bpw` overall (~16.4 GiB routed experts + 15.7 GB 128-D PLE n-gram table); **includes bundled EXL3 MTP & tokenizer** |
| **Qwen3.8-Flash-Next** | [EXL3 3.05 bpw (`3.05bpw_h5_ng5`)](https://huggingface.co/turboderp/Qwen3.8-Flash-Next-exl3/tree/3.05bpw_h5_ng5) | ~42.7 GiB routed experts + n-gram table |
| **Qwen3.8-Flash-Next** | [EXL3 4.05 bpw (`4.05bpw_h6_ng6`)](https://huggingface.co/turboderp/Qwen3.8-Flash-Next-exl3/tree/4.05bpw_h6_ng6) | ~56.7 GiB routed experts + n-gram table |
| **Qwen4 DFlash2 Drafter** *(optional, Qwen4-35B)* | [`Qwen4-35B-A3B-DFlash2-EXL3-4.00bpw`](https://huggingface.co/r0b0tlab/Qwen4-35B-A3B-DFlash2-EXL3-4.00bpw) | Direct compressed EXL3 block drafter (416 MiB VRAM); `--draft dflash2` or hybrid `--draft auto-df2` (`--spec 6` default) |
| **Qwen3.8 DFlash2 Drafter** *(optional, Qwen3.8)* | [`Qwen3.8-Flash-Next-DFlash2-EXL3-4.00bpw`](https://huggingface.co/r0b0tlab/Qwen3.8-Flash-Next-DFlash2-EXL3-4.00bpw) | Direct compressed EXL3 block drafter (586 MiB VRAM); alternative to [Qwen MTP](docs/QWEN_MTP.md) (`--spec 6` default) |
| **Tencent Hy4-Flash** | [`TandemLLM-Hy4-flash-EXL3-3.0`](https://huggingface.co/0xBakeer/TandemLLM-Hy4-flash-EXL3-3.0) | 3.08 bpw (~51.9 GiB routed experts + 40.9 GB Engram tables); **includes the EXL3 DFly2 drafter & tokenizer** |
| **Tencent Hy4-Flash** | [`TandemLLM-Hy4-flash-EXL3-3.5`](https://huggingface.co/0xBakeer/TandemLLM-Hy4-flash-EXL3-3.5) | 3.56 bpw overall; K3.5 routed experts, bundled EXL3 DFly2 drafter and tokenizer |
| **MiMo-V2.6-Flash-MOPD** *(experimental)* | [EXL3 2.20 bpw only](https://huggingface.co/vcruz305/MiMo-V2.6-Flash-MOPD-EXL3/tree/main/2.20bpw) | Separate experimental engine path; Linux only |

---

## Build Once

The commands below are for Linux. For setup by an AI coding agent, use the
**[Linux AMD guide](docs/AI_SETUP_EXL3_AMD.md)** or the
**[native Windows AMD guide](docs/AI_SETUP_EXL3_WINDOWS.md)**.
For EXL3, **do not use the upstream GGUF setup wizard or prebuilt GGUF binaries**.

### 1. Python environment & GPU architecture check

```sh
git clone --branch amd-exl3-community https://github.com/nasone32/Strata-EXL3-fork.git
cd Strata-EXL3-fork
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt -r tools/exl3/requirements.txt

# Check your exact ROCm GPU architecture (e.g. gfx1100, gfx1101, gfx1151, gfx1200, gfx1201):
rocminfo | grep -E '^\s*Name:\s*gfx'
```

Common values for `-DCMAKE_HIP_ARCHITECTURES`:
- **RDNA3 / RDNA3.5:** `gfx1100` (RX 7900 XTX / XT / GRE / W7900), `gfx1101` (RX 7800 XT / 7700 XT), `gfx1102` (RX 7600), `gfx1151` (Ryzen AI Max / Radeon 8060S)
- **RDNA4:** `gfx1201` (RX 9070 XT / RX 9070 / Radeon AI PRO R9700), `gfx1200` (RX 9060 XT / RX 9060)
- **Multi-arch binary:** `-DCMAKE_HIP_ARCHITECTURES="gfx1100;gfx1201"`

### 2. Build Qwen4-35B-A3B EXL3 (`build-qwen4-exl3-hip/strata`)

```sh
cmake -S . -B build-qwen4-exl3-hip -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH=/opt/rocm \
  -DSTRATA_ENABLE_HIP=ON -DSTRATA_ENABLE_CUDA=OFF -DSTRATA_QWEN4_35B=ON \
  -DCMAKE_HIP_ARCHITECTURES=gfx1100   # replace with your gfx11* or gfx12* target
cmake --build build-qwen4-exl3-hip --target strata -j4
```

*(On first launch, `run_exl3.py` automatically detects `"model_type": "qwen4_moe"`, selects
`build-qwen4-exl3-hip/strata`, converts `<model>/tokenizer.json` -> `<model>/tokenizer`, and
extracts the checkpoint's bundled `mtp.*` EXL3 tensors into `<model>/mtp-rt` with zero extra
downloads needed.)*

### 3. Build Qwen3.8-Flash-Next EXL3 or NemoChonk (`build-hip-exl3/strata`)

```sh
cmake -S . -B build-hip-exl3 -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH=/opt/rocm \
  -DSTRATA_ENABLE_HIP=ON -DSTRATA_ENABLE_CUDA=OFF -DSTRATA_BUILD_TESTS=ON \
  -DCMAKE_HIP_ARCHITECTURES=gfx1100   # replace with your gfx11* or gfx12* target
cmake --build build-hip-exl3 --target strata -j4
```

*(CMake fetches the pinned llama.cpp source dependency automatically, or pass
`-DSTRATA_GGML_DIR=/path/to/llama.cpp`. Use `-j2` or `-j4` if RAM is tight.
Both `build-qwen4-exl3-hip/strata` and `build-hip-exl3/strata` can coexist side by side.)*

**Optional: Calibrate `hipBLASLt` prefill tables for your GPU & ROCm build (`tools/tune_hipblaslt.py`):**
- At launch, `tools/run_exl3.py` automatically loads a matching `hipBLASLt` prefill table when one exists
  (`~/.cache/strata/hipblaslt/<arch>-hipblaslt-<version>.txt` first, then `tools/hip/<arch>-hipblaslt-<version>.txt`).
- Shipped tables cover `gfx1100` on ROCm `core-7.14` (`100401`, 277 rows across Qwen4-35B, Qwen3.8, and MiMo)
  and ROCm `10.2` (`100500`, 62 rows). Because `hipBLASLt` solution IDs depend on **both your GPU family**
  (for example **RDNA4** `gfx1200`/`gfx1201` RX 9060 XT / RX 9070 XT, smaller **RDNA3** cards like `gfx1101`
  RX 7800 XT or `gfx1102` RX 7600, or **RDNA3.5** `gfx1151`) **and your exact ROCm library build**, run the
  one-command calibrator once (~60–90 seconds) if no table matches your machine or after upgrading ROCm:
  ```sh
  .venv/bin/python tools/tune_hipblaslt.py                 # calibrates Qwen4 + Qwen3.8 + MiMo into ~/.cache/strata/hipblaslt/
  .venv/bin/python tools/tune_hipblaslt.py --preset qwen4  # or calibrate only one model family (~20s)
  ```
  *(Affects prompt prefill only, never decode. Measured on RX 7900 XTX, ROCm `core-7.14`: per-shape GEMMs run
  `4.34×` median / `22.6×` max faster than plain `hipBLAS` and `1.5×–2.9×` faster than `WMMA_64` on BF16
  projections — cutting BF16 PLE prefill time by `34–37%`, lifting BLAS-only dense prefill `2,369 → 4,444 tok/s`
  (`+87.6%`), and nudging full `PF_GEMM` + `rmtile` 45.8K-token prefill from `4,541 → 4,583 tok/s` on Qwen4
  `4.5 bpw` and `2,490 → 2,509 tok/s` on Qwen3.8 `4.05 bpw`. Pass `--hipblaslt-tuning off` to disable.)*

**Optional Qwen3.8 drafter setup (pick MTP or EXL3 DFlash2 for ~2× faster decode):**
- **MTP (`--mtp-dir /path/to/mtp/rt`):** uses the exact same `mtp/rt` folder as GGUF Strata (reuse
  an existing `Strata-data/mtp/rt` directly, or fetch & pack the ~4.9 GB BF16 MTP draft tensors
  into an ~0.8 GB `Q2_0` runtime once; see [docs/QWEN_MTP.md](docs/QWEN_MTP.md)):
  ```sh
  python tools/mtp_fetch.py fetch --out /path/to/mtp
  python tools/mtp_fetch.py verify --out /path/to/mtp
  python tools/mtp_pack.py --src /path/to/mtp --experts q2_0 --out /path/to/mtp/mtp-q2_0.gguf
  python tools/mtp_rt.py --gguf /path/to/mtp/mtp-q2_0.gguf --out /path/to/mtp/rt
  cp -n data/draft_vocab.bin /path/to/mtp/rt/draft_vocab.bin
  ```
- **EXL3 DFlash2 (`--draft dflash2 --dflash2-dir ...`):** download
  [`r0b0tlab/Qwen3.8-Flash-Next-DFlash2-EXL3-4.00bpw`](https://huggingface.co/r0b0tlab/Qwen3.8-Flash-Next-DFlash2-EXL3-4.00bpw)
  (~586 MiB, ready to use with no packing step).

### 4. Build Tencent Hy4-Flash EXL3 (`strata-hy4`)

`strata-hy4` is a standalone runner (no llama.cpp dependency needed) and uses the
tokenizer and EXL3 DFly2 drafter already inside the Hy4 checkpoint directory:

```sh
cmake -S . -B build-hy4-exl3-hip -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH=/opt/rocm \
  -DSTRATA_HY4_ONLY=ON -DSTRATA_HY4_EXL3=ON -DSTRATA_ENABLE_HIP=ON \
  -DCMAKE_HIP_ARCHITECTURES=gfx1100   # replace with your gfx11* or gfx12* target
cmake --build build-hy4-exl3-hip --target strata-hy4 -j4
```

---

## Start the Server (Port `8085`)

**No long environment-variable recipes or offline disk repacks are needed.** All
RDNA3/RDNA4 kernel, speculative-window, DMA, prefill, online adaptation, and fast
in-RAM Band-8 optimizations are enabled by default inside the engines. Ready-made
scripts are in the root directory and in [`examples/`](examples/README.md).

### Qwen4-35B-A3B EXL3 (`3.05 bpw` & `4.5 bpw`, up to `1M` Context)

```sh
# 1 GPU — 3.05 bpw on 24 GB VRAM fits 100% of experts in VRAM automatically (0 GiB expert RAM);
#         4.5 bpw (or smaller GPUs) automatically offloads overflow experts to fast Band-8/Swz2 RAM:
./examples/qwen4-35b-exl3-1gpu.sh --model-dir /path/to/Qwen4-35B-A3B-EXL3-3.05bpw
./examples/qwen4-35b-exl3-1gpu.sh --model-dir /path/to/Qwen4-35B-A3B-EXL3-4.5bpw

# 2 GPUs — put your fastest PCIe slot (x16) first. Placement and BAR1 P2P default to auto:
./examples/qwen4-35b-exl3-2gpu-peer.sh --model-dir /path/to/Qwen4-35B-A3B-EXL3-4.5bpw
# 2 GPUs with DFlash2, one slot, 64K context, greedy decoding:
./examples/qwen4-35b-exl3-2gpu-dflash2.sh --model-dir /path/to/Qwen4-35B-A3B-EXL3-4.5bpw --dflash2-dir /path/to/Qwen4-35B-A3B-DFlash2-EXL3-4.00bpw
# Slower peer: try 30% of the experts on GPU 1, or use --peer-balance off for overflow only.
./examples/qwen4-35b-exl3-2gpu-peer.sh --model-dir /path/to/Qwen4-35B-A3B-EXL3-4.5bpw --peer-balance 30

# 1M Context (1,048,576 tokens) — automatically offloads KV to pinned RAM with 128K resident in VRAM:
./examples/qwen4-35b-exl3-1gpu.sh --model-dir /path/to/Qwen4-35B-A3B-EXL3-4.5bpw --max-context 1048576 --kv fp16
./examples/qwen4-35b-exl3-2gpu-peer.sh --model-dir /path/to/Qwen4-35B-A3B-EXL3-4.5bpw --max-context 1048576 --kv fp16

# Low-VRAM GPUs (8–16 GB) or manual override of automatic KV-resident sizing:
./examples/qwen4-35b-exl3-1gpu.sh --model-dir /path/to/Qwen4-35B-A3B-EXL3-3.05bpw --max-context 262144 --kv-resident 65536

# Experimental 2-GPU Chunk Pipeline Prefill (boosts long-prompt prefill up to ~7,400 tok/s; not with --parallel; bump --reserve 1024 to avoid low-VRAM paging warnings):
./examples/qwen4-35b-exl3-2gpu-peer.sh --model-dir /path/to/Qwen4-35B-A3B-EXL3-4.5bpw --peer-prefill-pipe --reserve 1024

# Highly experimental — more routed experts per token (--experts 16 instead of Qwen4-35B's default 8; 1..32):
# Explores higher output quality at the expense of speed (~2× routed-expert work per token). Works on 1 GPU and 2 GPUs (main + peer).
# Add --token-alpha (alias --moe-token-alpha) to normalize all N expert weights by the training top-k_train mass (k_train=8 on Qwen4-35B):
./examples/qwen4-35b-exl3-1gpu.sh --model-dir /path/to/Qwen4-35B-A3B-EXL3-4.5bpw --experts 16 --token-alpha
./examples/qwen4-35b-exl3-2gpu-peer.sh --model-dir /path/to/Qwen4-35B-A3B-EXL3-4.5bpw --experts 16 --token-alpha

# Several requests at once (an agent that runs sub-agents, several chats): --parallel N keeps up to N
# conversations open and decodes them together. A request on its own keeps the fast single-request path. See below.
./examples/qwen4-35b-exl3-1gpu.sh --model-dir /path/to/Qwen4-35B-A3B-EXL3-3.05bpw --parallel 2 --max-context 125000 --kv q4_0
./examples/qwen4-35b-exl3-2gpu-peer.sh --model-dir /path/to/Qwen4-35B-A3B-EXL3-4.5bpw --parallel 4 --max-context 250000 --kv q8_0
```

**How Qwen4-35B-A3B manages VRAM, Peer GPU, RAM, SSD, MTP, and `1M` Context automatically:**
- **Automatic 100% VRAM residency when VRAM fits:** If your GPU has enough free VRAM above `--reserve`
  (for example a 24 GB card running `3.05 bpw` with a standard `64K`–`200K` `q8_0` KV cache),
  Strata keeps **100% of routed experts in VRAM (`256/256` per layer)** and skips the RAM expert arena
  and CPU tier (`0 GiB` expert RAM). Measured on `1× RX 7900 XTX` (`qwen4-35B-exl3-3bpw`): this
  100%-VRAM mode saves ~`18 GiB` of host RAM and decodes ~`14%` faster (`130.3` greedy / `177.1 tok/s`
  thinking, `231.0 tok/s` with DFlash2), whereas RAM-backed direct DMA gives ~`11%` faster 8k prefill
  (`~4,645–4,692 tok/s` vs `~4,190 tok/s`) at the cost of pinning host RAM and slightly slower decode
  (`114.5–119.1` greedy / `153.1 tok/s` thinking).
- **One-GPU decode graph when all experts are in VRAM:** When the expert cache holds `256/256` experts of
  every layer in one RDNA3/RDNA4 GPU (the engine log then says `100% VRAM all-resident DualGU graph
  armed`), each decode step's experts are planned and run on the GPU from one recorded graph instead of
  the host handing over layer after layer. On by default. On a 24 GB card this is the `3.05 bpw` default
  launch, and the `4.5 bpw` default launch when the reserve leaves room for all experts (`64K` context:
  `256/256` with `--reserve 512`, `243/256` with `--reserve 1700`, so no graph there). The tested Qwen3.8
  setup used RAM for overflow experts and did not arm the graph. The graph also stays off with a peer
  GPU or while a long prompt has borrowed expert cache space. Measured on one RX 7900 XTX, 2026-12-08,
  against the previous build, default launches: `3.05 bpw`
  chat decode `123.3 → 134.2 tok/s`, agent sessions `122.7 → 131.5 tok/s`; `4.5 bpw` chat decode
  `123.0 → 135.9 tok/s`, agent sessions `118.7 → 130.9 tok/s`; prompt speed the same within `0.4 %`.
  The graph rounds each expert's output to half precision before adding, so a greedy answer can pick
  another word where two were nearly tied (`2` of `8` test prompts on each of `3.05 bpw` and `4.5 bpw`);
  `STRATA_EXL3_AR_GRAPH=0` turns it off.
- **Single-GPU automatic RAM expert offload:** On 1 GPU, whenever routed experts do not all fit in VRAM
  (e.g. `4.5 bpw` on 24 GB with a `1700` MiB reserve, or `3.05 bpw` on 8–16 GB cards), overflow
  experts are automatically staged
  in fast in-RAM `Band-8` (AVX-512BW) or `Avx2Swz2` (AVX2) with CPU singleton-miss help (or pass
  `--resident 0` on 16–32 GB RAM PCs to stream from SSD).
- **Qwen4 two-GPU placement (`--peer-balance auto|on|off|PERCENT`):** List the primary first
  (`--gpu 0,1 --peer-device 1`). `auto` (default) tries a **50/50 split (128/128 experts per layer)**
  on any compatible two-GPU RDNA3/3.5/4 pair (single slot, BAR1 P2P, automatic cache sizing,
  complete expert profile), including when GPU 0 alone could hold all experts.
  `off` fills GPU 0 first and sends only overflow to GPU 1.
  `on` explicitly requests the 50/50 split; a number from `1` to `75` requests
  a percentage of experts per layer on GPU 1, rounded to the nearest expert.
  The profile selects which experts each GPU holds. The split stays fixed during
  decode, so the percentage of routed work can differ. For a slower
  peer compare `--peer-balance 30` with `--peer-balance off` on your workload.
  All Qwen3.8, Qwen4 and NemoChonk RDNA3/3.5/4 optimizations default on across
  supported `gfx11*`/`gfx12*` WMMA targets (measured on RX 7900 XTX; set
  `STRATA_EXL3_RDNA_FAST=0` to opt out).
  Balancing requires automatic cache sizing, a complete expert profile, BAR1 P2P
  and room for all experts across both cards within the VRAM reserves. If the
  requested split cannot fit, the peer allocation fails or the P2P probe fails,
  Strata falls back to the original placement. Check the `Qwen4 P2P balance`
  and `peer subset` startup messages. The setting does not change `--parallel`,
  pipeline prefill, `--resident peer` or manually capped expert caches.
- **Fast SSD N-Gram PLE (`--ple-io direct` default):** The 15.7 GB `ngram_embedding.safetensors` 128-D
  PLE table stays on SSD and streams via 64-thread async `O_DIRECT` + a 4M-row hot cache + 8-thread
  parallel batch gather (zero multi-GB RAM residency needed).
- **Bundled MTP drafter (`--spec 3` default, tunable with `--spec N`):** `run_exl3.py` automatically
  builds `<model>/mtp-rt` from the checkpoint's bundled `mtp.*` EXL3 weights on first start and defaults
  to **`--spec 3`** (measured fastest on Qwen4-35B). Pass **`--spec N`** (for example `--spec 2` or
  `--spec 4`) to tune the speculative verify window size for your workload. Note that **`--no-mtp` is
  refused in server mode**; choose `--draft mtp` (default), `--draft dflash2`, or `--draft auto-df2`.
- **Default Hadamard-rotated `--kv q8_0` & Automatic Long-Context KV-to-RAM Offload (`--kv-resident`):**
  - On Qwen EXL3, **`--kv q8_0` is the default leaner KV cache format**: 8-bit K/V stored through a
    256-dim Walsh-Hadamard rotation (`--kv q8` alias), cutting KV memory in half compared to `--kv fp16`
    while dispersing outlier channels across the head. Pass `--kv fp16` for 16-bit KV, or `--kv k8v4` /
    `--kv q4_0` when you want an even smaller KV footprint per token.
  - When `--max-context` (together with any `--parallel` slots) would leave too little VRAM on GPU 0 for
    the expert cache — and free system RAM can hold the full-context KV copy — Strata automatically
    streams the QSA KV cache from pinned RAM and picks the largest resident VRAM window (`131072`,
    `65536`, or `32768` cells/layer) that preserves expert-cache headroom. GPUs with more VRAM
    (`32–48 GB`) or shorter contexts automatically keep larger or full KV in VRAM; pass
    `--kv-resident N` to set a fixed VRAM window manually.
- **Highly Experimental Active-Expert Override (`--experts 16`) & Token Alpha (`--token-alpha`):** Off by
  default (Qwen4-35B routes `8` of `256` experts per token/layer, Qwen3.8 routes `10` of `512`). Passing
  **`--experts 16`** (`1..32`, supported on **1 GPU** and **2 GPUs main + peer**, solo or `--parallel`) is
  a **highly experimental** knob intended to explore higher output quality at the expense of speed (~2×
  routed-expert work per token). Pairing it with **`--token-alpha`** (alias **`--moe-token-alpha`**, or
  `STRATA_MOE_TOKEN_ALPHA=1`) normalizes all `N` routed expert weights by the model's original
  training-time top-`k_train` probability mass (`k_train = 8` on Qwen4-35B, Eq. 4 *"Token Alpha"* from
  Ebing & Glavaš, *Watch Your Norms*, arXiv:2612.13386) instead of diluting the top-8 weights by
  renormalizing all 16 to sum to 1 — fused into the 1-warp router kernel in both prefill and decode with
  zero latency overhead. Measured on RX 7900 XTX (`2026-12-11`, Qwen4-35B `--experts 16`, 160-token greedy
  decode): `82.4 tok/s` on 1 GPU (`3.05 bpw`), `86.2 tok/s` on 1 GPU (`4.5 bpw`), and `67.7 tok/s` solo /
  `131.5 tok/s` aggregate across 4 concurrent slots on 2 GPUs (`4.5 bpw`, `--parallel 4`).
- **Experimental 2-GPU Chunk Pipeline Prefill (`--peer-prefill-pipe`):** Off by default. When enabled on
  a 2-GPU setup with sufficient free peer VRAM (e.g. `2× 24 GB`), Strata clones the upper half of the
  model (`L20..39` dense weights, `256/256` `L20..39` experts, upper-half GDN/QSA session, and MTP KV
  builder) into Peer GPU 1's free VRAM and gives GPU 0 `256/256` resident experts on `L0..19`. Prompts
  of `>= 4,096` tokens are pipelined across both GPUs in parallel over non-blocking full-duplex P2P BF16
  streams (up to **`~7,400 tok/s`** prefill), while decode stays 100% on GPU 0 + the BAR1 P2P peer tier.
  Enable it by appending **`--peer-prefill-pipe`** (or `STRATA_EXL3_PF_PIPE=1`), and bump `--reserve`
  to **`1024`** to avoid low-VRAM driver-paging warnings.

#### Several Requests at Once (`--parallel N`)

By default the server answers one request at a time and the others wait in a queue. With `--parallel N` it keeps
up to N conversations open and decodes them in the same pass. Each one is a little slower than a request on its
own; together they produce more. This is for coding agents that run sub-agents in the background and for anyone
chatting in several windows at once. A request on its own keeps the fast single-request path, and the API is the
same, so a client needs no setting beyond sending its requests at the same time.

What to expect, measured on RX 7900 XTX (24 GB) with Qwen4-35B-A3B EXL3 on 2026-12-08 (`tok/s` = output tokens per
second, the streams' rates added):

| Server | One request alone | 2 at once | 4 at once |
| --- | ---: | ---: | ---: |
| 1 GPU, `3.05 bpw`, `--parallel 2 --max-context 125000 --kv q4_0` | 141.9 tok/s | 166.5 tok/s | — |
| 1 GPU, `3.05 bpw`, `--parallel 4 --max-context 65536 --kv q4_0` | 141.9 tok/s | — | 184.4 tok/s |
| 1 GPU, `4.5 bpw`, `--parallel 2 --max-context 65536 --kv q8_0` | 118.4 tok/s | 153.5 tok/s | — |
| 2 GPUs, `4.5 bpw`, `--parallel 4 --max-context 250000 --kv-resident 131072 --kv q8_0` | 120 tok/s | 157 tok/s | 192 tok/s |

With four Qwen4-35B requests at once each one gets roughly 39 to 55 tok/s, so nobody waits for the others to finish first.

Measured on **2× RX 7900 XTX (24 GB)** with **Qwen3.8-Flash-Next EXL3 `4.05 bpw`** on 2026-12-10 (`--kv q8_0`, MTP, automatic `--kv-resident`; end-to-end wall `tok/s` across concurrent 160-token requests, with pure decode window `tok/s` in parentheses):

| Server | One request alone | 2 at once | 3 or 4 at once |
| --- | ---: | ---: | ---: |
| 2 GPUs, `4.05 bpw`, `--parallel 3 --max-context 250000 --kv q8_0` | 71.9 tok/s | 70.8 tok/s (79.4 decode) | 74.5 tok/s (88.8 decode, 3 slots) |
| 2 GPUs, `4.05 bpw`, `--parallel 4 --max-context 250000 --kv q8_0` | 69.5 tok/s | 62.1 tok/s (76.5 decode) | 78.2 tok/s (90.6 decode, 4 slots) |
| 2 GPUs, `4.05 bpw`, `--parallel 4 --max-context 65536 --kv q8_0` | 69+ tok/s | 66.6 tok/s | 83.3 tok/s (95.0 decode, 4 slots) |

**Levers to customize `--parallel` (Qwen4-35B & Qwen3.8-Flash-Next):**
- **`--parallel N` (`2..8`, aliases `--slots N` / `--batch N`):** Number of concurrent conversations to keep active in VRAM/RAM. Set `N` to the concurrency you actually run (e.g. a coding agent + its active sub-agents).
- **`--kv q8_0` (default) | `k8v4` | `q4_0` | `fp16`:** Per-slot KV format. `q8_0` (Hadamard-rotated 8-bit) is the default balance of quality and memory; `k8v4` or `q4_0` make each slot cheaper in VRAM and RAM; `fp16` keeps 16-bit KV.
- **`--max-context TOKENS` & `--kv-resident CELLS`:** Long multi-slot contexts automatically stream QSA KV from pinned system RAM (`131072`, `65536`, or `32768` cells/layer in VRAM depending on free GPU VRAM and host RAM). Pass `--kv-resident N` explicitly only if you want to force a specific VRAM KV window.
- **`--reserve MIB` & `--peer-reserve MIB`:** Free-VRAM headroom (`512` for a headless GPU on Qwen4, `640` on Qwen3.8, `1024` on tight 2-GPU Qwen3.8, `1700` for a GPU driving a monitor).
- **`--no-batch-mtp`:** Per-slot MTP drafting (`--batch-mtp`) turns on automatically when MTP is active; pass `--no-batch-mtp` to disable per-slot drafting.
- **`--prefill TOKENS` & `--prompt-cache N` / `--prompt-cache-every TOKENS`:** Prompt chunk size (`8192` default on Qwen; lower on 8–12 GB cards) and retained multi-turn conversation checkpoints.

Things to know before turning it on:

- **Every slot costs VRAM.** A slot is a whole extra conversation state, and its VRAM comes out of what the expert
  cache would otherwise hold. At a `250K` context with `q8_0` KV and `128K` of it in VRAM, each slot took `1.72 GiB`
  on the primary GPU. With four slots on 2 GPUs the primary held `100` of `256` experts per layer and the peer GPU
  the other `156` (about `220` stay on the primary without slots); on 1 GPU with `4.5 bpw`, `64K` context and two
  slots, `182` of `256` stayed in VRAM and the rest ran from RAM. The engine sizes the expert cache
  after allocating the slots. On the primary GPU, its reserve budget is `--reserve` (at least `512 MiB`)
  plus `384 MiB` for decode graphs without `--parallel`; with `--parallel` it uses `1,024 MiB` or
  `--reserve`, whichever is larger.
  Measured on a card that drives a display with `--reserve 1700`, `4.5 bpw`, `64K` context: `1,546 MiB` of
  VRAM stayed free with everything loaded and two slots, against `1,702` to `1,946 MiB` without slots.
  A shorter `--max-context` and `--kv q4_0` make slots cheaper. Ask only for as many slots as you really use
  at the same time (a parent agent plus its sub-agents), and test the launch with `--dry-run` first.
- **Prompts are read one at a time.** Each new conversation's first prompt is read on its own (about `1.5 s` per
  `5,000` tokens on this GPU), so sub-agents that start together begin one after another. While a long prompt is
  being read, the other slots keep decoding, only slower.
- **A conversation keeps its context only while it has a slot.** With more conversations alive than slots, the
  oldest one is dropped and reads its whole history again when it returns. The engine log says how many slots it
  actually carved (`--batch: N slot sessions ...`). When other conversations start, the one that was running is
  moved into a slot so it keeps its context: in an opencode run (parent, three sub-agents, then the parent again)
  the parent's next request read `140` of its `7,064` tokens in `255 ms`, where it used to read `7,053` tokens in
  `1,984 ms`.
- **On 2 GPUs the direct GPU-to-GPU link (BAR1 P2P) is used with `--parallel` too.** Each window hands the
  layer's data to the peer GPU directly instead of staging it through the CPU. Measured with one binary and the
  same prompts, link off against link on: one request alone 113 to 119 against 119 to 121 tok/s (code-review
  prompts) and 103 to 106 against 111 to 124 tok/s (essays); four requests at once 178 to 179 against 191 to 193
  and 174 to 177 against 188 to 191 tok/s. Prefill was the same within its run-to-run spread. The engine prints
  `P2P active` at start, or `P2P disabled (fallback to host)` with the reason; `--peer-p2p off` turns it off.
- **Not supported together with `--parallel`:** `--peer-prefill-pipe`, `--resident peer`, `--draft dflash2`, and
  models other than the Qwen EXL3 ones. The launcher refuses these combinations and names the flag. The pipeline
  prefill is a question of VRAM: it keeps its own copy of the upper half of the model on the peer GPU, about
  `15 GiB` at a `250K` context, and with `--parallel` the peer GPU already holds the experts the slot sessions
  pushed off the primary GPU (`10.3 GiB` with four slots).
- **MTP drafting stays on for every slot** (`--batch-mtp`, added automatically with `--parallel 2` or more when
  MTP is active; `--no-batch-mtp` turns it off).
- **Greedy answers can differ from a solo run.** On Qwen EXL3, processing several requests in one decode
  step can change the output, including with the direct GPU link turned off.
- **The model ID.** The server answers to any model name in a request and advertises `qwen4-35b-a3b` for Qwen4-35B
  and `qwen3.8-flash-next` for Qwen3.8 unless you pass `--model-name`.

To watch it work, open `http://127.0.0.1:8085` or read `http://127.0.0.1:8085/slots` (each slot: idle, reading or
decoding) and `/metrics` (`live.slots` with each slot's `tok_s`, `hardware.tok_s` for all of them together). How the
slots are used, and what they cost on other hardware, is in [docs/BATCHING.md](docs/BATCHING.md); the setup notes are
in [docs/AI_SETUP_EXL3_AMD.md](docs/AI_SETUP_EXL3_AMD.md).

### Qwen3.8-Flash-Next EXL3

```sh
# 1 GPU (auto VRAM cache + fast in-RAM Band-8 + bounded CPU singleton-miss help):
./examples/qwen-exl3-1gpu.sh --model-dir /path/to/qwen-3.05bpw --mtp-dir /path/to/mtp/rt

# 1 GPU with the compressed EXL3 DFlash2 drafter instead of MTP:
./examples/qwen-exl3-1gpu.sh --model-dir /path/to/qwen-4.05bpw \
  --draft dflash2 --dflash2-dir /path/to/Qwen3.8-Flash-Next-DFlash2-EXL3-4.00bpw

# 2 GPUs (full RAM residency; single-slot CPU assistance defaults on with AVX-512BW):
./examples/qwen-exl3-2gpu-peer.sh --model-dir /path/to/qwen-3.05bpw --mtp-dir /path/to/mtp/rt
./examples/qwen-exl3-2gpu-peer.sh --model-dir /path/to/qwen-4.05bpw --mtp-dir /path/to/mtp/rt
# If decode stalls or slows down, retry with CPU assistance disabled:
./examples/qwen-exl3-2gpu-peer.sh --model-dir /path/to/qwen-4.05bpw --mtp-dir /path/to/mtp/rt --cpu off

# 2 GPUs with lower pinned-RAM footprint (--resident peer: peer-owned experts live only in peer VRAM):
./examples/qwen-exl3-4bpw-resident-peer.sh --model-dir /path/to/qwen-4.05bpw --mtp-dir /path/to/mtp/rt

# 2 GPUs with parallel slots & long context (auto RAM KV streaming + Hadamard q8_0 KV):
./examples/qwen-exl3-2gpu-peer.sh --model-dir /path/to/qwen-4.05bpw --mtp-dir /path/to/mtp/rt --parallel 4 --max-context 250000

# Optional wider sparse-attention recall on long prompts (--qsa-indexer 4096 instead of model default 2048; no extra build needed):
./examples/qwen-exl3-2gpu-peer.sh --model-dir /path/to/qwen-4.05bpw --mtp-dir /path/to/mtp/rt --qsa-indexer 4096
```

- **Optional `--qsa-indexer 4096` (Qwen long-context recall):** QSA full-attention layers select up to
  `2048` KV cells per query by default. Passing `--qsa-indexer 4096` (any multiple of 4 in `256..16384`)
  doubles sparse-attention selection width beyond 2,048 tokens of context at runtime using the **same
  `strata` binary** (works on both Qwen4-35B and Qwen3.8).

On 2-GPU launches (`--peer-device` / `--peer`), **direct PCIe BAR1 peer-to-peer decode is enabled
automatically (`--peer-p2p auto`, alias `--enable-p2p`)** whenever a startup C++ hardware probe
verifies bidirectional BAR1 integrity and measures BAR1 round-trip latency faster than host staging
(for example `P2P active: BAR1 RTT 12.1 us vs host 54.3 us`). If P2P is unavailable or slower on
your topology, the engine automatically falls back to host staging (`P2P disabled (fallback to host): ...`).
Pass `--peer-p2p off` to force host staging or `--peer-p2p on` to force BAR1 P2P; if your system
blocks P2P and you want to unlock it, enable **Above 4G Decoding / Resizable BAR** in BIOS and boot
Linux with `amd_iommu=pt`. Full architecture and benchmark details: [docs/EXL3_PCIE_P2P.md](docs/EXL3_PCIE_P2P.md).

### Vision on Qwen4 and Qwen3.8 EXL3

**Vision is optional and off by default.** For text-only serving, omit `--vision`;
you don't need PyTorch or `--vision-python`.

To enable images, add `--vision cpu` to encode on the CPU, `--vision gpu` for
the main GPU, or `--vision peer` for the GPU selected by `--peer-device`.
`--vision yes` is an alias for `gpu`. `--vision-tokens N` caps each image at
`N` tokens (default 1,024).

```bash
.venv/bin/python tools/run_exl3.py --model-dir /path/to/qwen4-or-qwen38-exl3 \
  --gpu 0,1 --peer-device 1 --reserve 512 --peer-reserve 1700 \
  --parallel 4 --vision peer --vision-python /path/to/rocm-venv/bin/python
```

The encoder uses the model's existing safetensors. EXL3 weights stay packed on
the GPU, and dense BF16 weights stay BF16. The encoder Python needs PyTorch,
NumPy and Pillow (ROCm PyTorch for either GPU mode). If those are installed in
the launcher's environment, omit `--vision-python`. The standard Strata `.venv`
does not install PyTorch. See [Set up the vision Python](docs/AI_SETUP_EXL3_AMD.md#set-up-the-vision-python)
to check an existing environment or create one.

If the GPU vision Python process uses a full CPU core while idle, see
[GPU vision uses a CPU core while idle](docs/AI_SETUP_EXL3_AMD.md#gpu-vision-uses-a-cpu-core-while-idle).
We reproduced this with one bundled ROCm runtime; a compatible system ROCm
library resolved it on the tested machine.

The GPU encoder loads and warms up before the text engine sizes its expert
cache. `--reserve` and `--peer-reserve` still set free-VRAM headroom: **don't add
the vision encoder's size to either flag**. With `--parallel`, an image request
takes a free slot (`BGENI`) with its own per-slot M-RoPE table and decodes
alongside active text and image requests in the other slots. Vision cannot be
combined with `--peer-prefill-pipe` or `--draft dflash2`.
See the [AI setup guide](docs/AI_SETUP_EXL3_AMD.md#images-with-qwen4-and-qwen38-exl3)
for measured VRAM use and image encoding times.

### Tencent Hy4-Flash EXL3

```sh
# 1 GPU (profile-seeded VRAM cache + online --expert-adapt + 52 GiB Band-8 RAM arena + bundled GPU DFly2):
./run-hy4.sh --model-dir /path/to/hy4-flash-exl3 --kv q8_0

# 2 GPUs (primary GPU 0 + peer GPU 1 + auto BAR1 P2P + --expert-adapt + Band-8 RAM arena + GPU DFly2):
./run-hy4-peer.sh --model-dir /path/to/hy4-flash-exl3 --kv q8_0

# 250K–500K long context with Hadamard-rotated Q8_0 KV cache (works on both 3.08 bpw and 3.56 bpw):
./run-hy4-peer.sh --model-dir /path/to/TandemLLM-Hy4-flash-EXL3-3.5 --max-context 500000 --kv q8_0
```

**Recommended for long context & maximum VRAM expert cache: `--kv q8_0`** *(default `--kv fp16` for
backwards compatibility)*. `--kv q8_0` quantizes the shared 512-channel MLA KV latent to INT8 after
applying **signed orthonormal 32-channel Hadamard rotations** to disperse channel outliers and minimize
perplexity / KL divergence loss, while keeping the 64-channel RoPE tail in FP16 and attention
accumulation in FP32. At 500,000 tokens of context capacity, `--kv q8_0` saves **~2.72 GiB** of VRAM
on the main GPU (leaving room for ~26 more hottest experts per MoE layer in VRAM or higher context
limits on 16–24 GB cards). See [docs/HY4_FLASH_EXL3.md](docs/HY4_FLASH_EXL3.md).

*(At startup, `data/hy4-expert-profile.txt` populates VRAM with the hottest ranked experts;
from there, `--expert-adapt` is enabled by default alongside `--draft` and tunes its
background fill budget to each card's effective PCIe link width. Pass `--no-expert-adapt`
to opt out and keep static placement.)*

Open **http://127.0.0.1:8085** in your browser, or connect OpenAI/Anthropic clients
to **http://127.0.0.1:8085/v1** (and **http://127.0.0.1:8085/v1/messages**).
Append `--dry-run` to any launcher to print the resolved JSON configuration without
starting the server, or `--open` to launch the browser when ready.

---

## Expected System RAM Occupation & Low-RAM Options

When routed experts fit 100% in GPU VRAM (such as Qwen4-35B `3.05 bpw` on 1× 24 GB GPU, or Qwen4-35B
`4.5 bpw` across 2× 24 GB GPUs), Strata automatically keeps **0 GiB** of RAM expert arena. When they
exceed VRAM, `--resident all` (Qwen) and `--expert-arena` (Hy4) stage overflow/routed experts in RAM
by default, and **you decide** whether to pass a lower-RAM flag based on `free -h`:

| Model & Quant | Mode / Flag | Expected System RAM Occupation | Notes |
| --- | --- | --- | --- |
| **Qwen4-35B `3.05 bpw`** | Auto 100% VRAM *(1× 24 GB+ or 2 GPUs)* | **0 GiB** expert arena (~1.5–2.5 GiB host) | All `40×256` experts (~11.5 GiB) fit in VRAM; PLE streams from SSD. |
| **Qwen4-35B `3.05 bpw`** | `--resident all` *(8–16 GB 1 GPU)* | **~11.9 GiB** pinned arena + ~2 GiB host | Fits easily on **32 GB+ RAM** (`--resident 0` for 16 GB RAM). |
| **Qwen4-35B `4.5 bpw`** | Auto 100% VRAM *(2× 24 GB GPUs)* | **0 GiB** expert arena (~1.5–2.5 GiB host) | Primary + overflow peer hold all `40×256` experts (~16.4 GiB) in VRAM. |
| **Qwen4-35B `4.5 bpw`** | `--resident all` *(1× 24 GB GPU)* | **~16.9 GiB** pinned arena + ~2 GiB host | Fits comfortably on **32 GB+ RAM** (`--resident 0` for 16 GB RAM; add ~20 GiB if `1M` FP16 KV is mirrored in RAM). |
| **Qwen3.8 `3.05 bpw`** | `--resident all` *(default)* | **~42.7 GiB** pinned arena + ~2–3 GiB host (**~45–46 GiB**) | Fits comfortably on **64 GB+ RAM** (1 or 2 GPUs). |
| **Qwen3.8 `3.05 bpw`** | `--resident peer` *(2 GPUs)* | **~25–30 GiB** pinned arena + ~2–3 GiB host | Peer-owned experts stay only in peer VRAM (scales with peer VRAM size). |
| **Qwen3.8 `3.05 bpw`** | `--resident 0` *(opt-out)* | **~2–4 GiB** process RAM (+ OS page cache) | File-backed expert staging from SSD; works on **16–32 GB RAM**. |
| **Qwen3.8 `4.05 bpw`** | `--resident all` *(default)* | **~56.7 GiB** pinned arena + ~2–3 GiB host (**~59–60 GiB**) | Recommended for **72–96 GB+ RAM** (1 or 2 GPUs). |
| **Qwen3.8 `4.05 bpw`** | `--resident peer` *(2 GPUs)* | **~37–41 GiB** pinned arena + ~2–3 GiB host | ~40.1 GiB measured at 7,200 peer slots; fits **64 GB RAM** on 2 GPUs. |
| **Qwen3.8 `4.05 bpw`** | `--resident 0` *(opt-out)* | **~2–4 GiB** process RAM (+ OS page cache) | File-backed expert staging from SSD (`--cpu off` or native CPU tier). |
| **Hy4-Flash `3.08 bpw`** | `--expert-arena` *(default)* | **~52.3 GiB** Band-8 arena + **~1.4 GiB** host copies (**~54–56 GiB** + OS-paged Engram reads) | Fits on **64 GB RAM** with a slim Linux OS, or comfortably on **72–96 GB+ RAM**. |
| **Hy4-Flash `3.08 bpw`** | `--no-expert-arena` *(opt-out)* | **~1.5–3 GiB** anonymous RAM (+ OS page cache) | Keeps the 51.9 GiB routed experts and 40.9 GB Engram tables file-backed on SSD (`--expert-adapt` stays off). |
| **Hy4-Flash `3.56 bpw`** | `--expert-arena` *(default)* | **~60 GiB** Native expert arena alone | Allow extra RAM for host weights, OS and Engram page cache. |

---

## PCIe Slot Placement, VRAM Reserves & Smaller GPUs (8–16 GB)

- **Multi-GPU PCIe slot ordering:** If your motherboard has different PCIe slot speeds
  (for example CPU-attached PCIe `x16` + chipset-attached PCIe `x4`), put the GPU in
  the **fastest slot (`x16`) as the main/primary GPU** (first in `--gpu`) and the GPU
  in the **slower slot (`x4`) as the peer GPU** (`--peer-device 1` on Qwen, `--peer 1`
  on Hy4).
- **VRAM reserves:** Use **`512 MiB`** (`--reserve 512` / `--peer-reserve 512`) for a
  **headless GPU** on **Qwen4-35B** and **Hy4-Flash**, and **`640 MiB`** (`--reserve 640`) for a
  **headless GPU** on **Qwen3.8-Flash-Next** (measured on `2× RX 7900 XTX` with Qwen3.8 `4.05 bpw`:
  `--reserve 512` left only `131 MiB` free on GPU 0 during an 8k prompt and triggered `#2065`
  driver-paging warnings, whereas `--reserve 640` cleared the warning on 1 GPU with no speed loss).
  On 2-GPU Qwen3.8 under tight VRAM, or with `--peer-prefill-pipe` on Qwen4, bump `--reserve` to
  **`1024`**. Use **`1700 MiB`** (`--reserve 1700` / `--peer-reserve 1700`) if the GPU drives a
  **monitor / desktop screen**.
- **Long-context KV streaming:** When `--max-context` (plus any `--parallel` slots) would crowd out the
  expert cache, Strata automatically streams QSA KV from pinned RAM (`131072`, `65536`, or `32768`
  cells/layer resident in VRAM depending on free VRAM and host RAM). Pass **`--kv-resident 65536`** or
  **`32768`** manually if you want to reserve extra VRAM for resident MoE experts.
- **8–12 GB GPUs (e.g. RX 7600, RX 7700 XT, RX 9060 XT):**
  - Qwen4-35B: `--max-context 16384 --prefill 2048 --reserve 512` (`1700` if driving a screen).
  - Qwen3.8: `--max-context 16384 --prefill 2048 --reserve 640` (`1700` if driving a screen).
  - Hy4: `--max-context 16384 --prefill-batch 1024` (if 0 routed expert slots fit in
    VRAM above the reserve, `strata-hy4` still runs all 42 dense/MLA layers and the
    GPU DFly2 drafter in VRAM while serving routed experts on the CPU).
- **16 GB GPUs (e.g. RX 7800 XT, RX 9070, RX 9070 XT):**
  - Default `32K`–`64K` context works directly; `--expert-cache auto` fills the remaining VRAM
    (fitting ~`182/256` slots/layer on Qwen4-35B `3.05 bpw` and ~`123/256` slots/layer on `4.5 bpw`
    even with `--reserve 1700` for an attached monitor).
- **Qwen3.8 on two GPUs with BAR1 P2P:** `--cpu auto` enables CPU assistance by
  default with AVX-512BW, one slot and `--resident all`. With inline GPU hits,
  the CPU handles up to four single-use experts per layer per verification window
  when their weights would otherwise come from RAM. If decode stalls, slows down
  or uses too much CPU, retry with **`--cpu off`**. This keeps BAR1 P2P enabled.
  See [measurements on a Ryzen 9 7950X and two RX 7900 XTX cards](mistral_qwen_comparison/15_qwen38_decode_changes.md).
- **Frequency-aware Cold-CPU + Adaptive Hot-GPU Cache on 1 GPU (`--cpu on` vs `--cpu off`):**
  - By default on 1 GPU when experts exceed VRAM, `STRATA_EXL3_SMART_HYBRID=1` combines **online
    GPU `LRU` cache adaptation** with **cold-expert CPU help**: when a layer's singleton misses
    stay within the CPU's hidden parallel budget (`4` on AVX-512, `2` on AVX2), the CPU computes
    them in the shadow of the GPU hit pass with zero PCIe uploads; when misses exceed that budget
    (a topic shift), the **coldest / speculative-draft (`Draft #1/#2`) misses** go to the CPU while
    the **hottest / committed-Token-0 misses** promote into the GPU VRAM cache via direct arena DMA.
  - Works out of the box on both **AVX-512BW (Zen 4/5)** and **older AVX2-only CPUs (Zen 2/3, e.g.
    Ryzen 5800X)** with zero repack-cache thrashing (`SWIZZLE=0`, `HYBRID=2`). On **AVX2-only
    (non-AVX-512BW) CPUs**, slower DDR4 systems, or 8–12 GB cards, benchmark **`--cpu on` (auto
    `Avx2Swz2`)** against **`--cpu off` (pure GPU SDMA)**: measured with simulated AVX2
    (`STRATA_EXL3_CPU_MAX_ISA=avx2` on `1× RX 7900 XTX`), `Avx2Swz2` cannot use direct GPU DMA during
    prefill (`−22%` on Qwen3.8 1-GPU: `1,640` vs `2,101 tok/s`) and pure GPU SDMA (`--cpu off`:
    `47.8` greedy / `43.9 tok/s` thinking) beat AVX2 CPU help (`40.9 / 40.9 tok/s`) on a fast PCIe
    4.0 x16 24 GB card, whereas on a tighter simulated 16 GB card (`--reserve 8700`) on Qwen4 `3.05 bpw`
    AVX2 `--cpu on` (`116.1 tok/s` greedy) slightly beat `--cpu off` (`114.5 tok/s`).
- **Updating an existing checkout:** Run `git pull` and rebuild `strata` (`cmake --build build-qwen4-exl3-hip --target strata -j4`
  and/or `build-hip-exl3`) so the updated C++ engine and Python launcher take effect (`<model>/tokenizer`
  auto-updates on next start).

---

## Automatic CPU-ISA In-RAM Expert Packing (Zero Disk Files Needed)

At startup, the engines automatically detect the host CPU's vector ISA and permute routed
expert trellises in RAM with **zero extra RAM overhead and zero disk files**:

- **Qwen4-35B-A3B & Qwen3.8-Flash-Next EXL3 (1 GPU + Smart Cold-CPU Hybrid):** When routed experts
  do not all fit in VRAM, 1-GPU launches automatically enable **`--repack-in-memory`** (`Band-8`) on
  **AVX-512BW** CPUs (covering `K=2..5` and half-integer `K=2.5, 3.5, 4.5`, with `HYBRID=4` on
  Qwen4-35B and `HYBRID=3` on Qwen3.8). On **AVX2 CPUs without AVX-512BW (Zen 2/3, e.g. Ryzen
  5800X)** the launcher instead arms `STRATA_QWEN_AVX2_SWZ2=memory` (`HYBRID=2`, `0 MiB` repack
  cache): the resident RAM arena itself holds every integer-rate expert (`K3`, `K4`) in the
  `Avx2Swz2` order and the CPU tier's `avx2_swz2` kernel reads it directly; half-rate experts
  (`K3.5`, `K4.5`) stay native, whole experts at a time. No GPU kernel reads that order, so each
  GPU upload unpermutes the trellis on the fly into the staging buffer. Measured per expert
  (gate+up+down at the Qwen3.8 shape 2560/640, 1 token, 0 MiB cache) on a Ryzen 9 7950X capped
  to the AVX2 tier with `STRATA_EXL3_CPU_MAX_ISA=avx2` (not a Zen 2/3 measurement): 1 thread
  `1.30-1.44x` warm, `1.69-1.72x` cold at K4 and `1.95-2.42x` cold at K3; 8 threads `1.43-1.63x`
  cold. Pass `--no-repack-in-memory` or `STRATA_QWEN_AVX2_SWZ2=0` to opt out. Two-GPU
  Qwen uses native weights even when the CPU assists with BAR1 P2P.
- **Tencent Hy4-Flash EXL3:** `--expert-arena` (enabled by default) stages all 20,992
  routed experts in RAM. For the `3.08 bpw` checkpoint, **AVX-512BW CPUs (Zen 4/5)** stage
  **`Band-8`** (`resident Band-8 RAM arena`), while **AVX2 CPUs without AVX-512BW (Zen 2/3,
  DDR4 systems)** automatically stage **`AVX2-Swz2`** (group-2 + planar dword transpose,
  `resident AVX2-Swz2 RAM arena`, measured `2.24×–2.63×` faster cold-RAM K3 CPU expert
  throughput on 6 cores with `0 MiB` extra repack cache, unpermuting on the fly when staging
  slots to GPU); the `3.56 bpw` checkpoint uses Native tile order for its half-rate K3.5 experts.

---

## NemoChonk

### Download the supported quant

On Linux with AMD ROCm, follow **[Build Once](#build-once), steps 1 and 3**.
The officially supported checkpoint is **[Turboderp EXL3 3.12 bpw](https://huggingface.co/turboderp/NemoChonk-Nano-95B-A7B-Preview-exl3/tree/sc_3.12bpw)**.
Check the model license. Keep all six shards, the index, configuration
and `tekken.json` together. MTP is bundled.

```sh
MODEL="$HOME/models/NemoChonk-Nano-95B-A7B-Preview-exl3-3.12bpw"
.venv/bin/python -m pip install -U huggingface_hub
.venv/bin/hf download turboderp/NemoChonk-Nano-95B-A7B-Preview-exl3 \
  --revision sc_3.12bpw --local-dir "$MODEL"
```

The same HIP binary detects the layout from `config.json` and retains
compatibility with the previous EXL3-INT8 3.25 bpw quant. Point `MODEL`
at either directory. No repacking or quant flag is needed.
**Experimental:** [Turboderp 4.12 bpw](https://huggingface.co/turboderp/NemoChonk-Nano-95B-A7B-Preview-exl3/tree/sc_4.12bpw)
uses the same launchers. Its seven shard headers were checked; full inference is unverified.
See [3.12 bpw measurements on two RX 7900 XTX cards](mistral_qwen_comparison/23_nemochonk_turboderp.md)
and [layout details](docs/MISTRAL5_HIP.md#turboderp-312-bpw).
The older launcher and memory measurements below use 3.25 bpw.

### Start on one or two GPUs

Choose **one** launcher. Both use `--family mistral5`, one slot, 65536
context, Q8 KV and bundled MTP. They set `--prefill 4096 --spec 2` based
on the [RX 7900 XTX measurements](mistral_qwen_comparison/13_prefill_dma.md).
The table below gives the generic `run-peer.sh --family mistral5` defaults.

```sh
LAUNCH=./examples/nemochonk-exl3-1gpu.sh
# For a P2P-capable pair, use this instead:
# LAUNCH=./examples/nemochonk-exl3-2gpu-peer.sh
"$LAUNCH" --model-dir "$MODEL" --dry-run
"$LAUNCH" --model-dir "$MODEL"
```

Open **http://127.0.0.1:8085** after startup. Check `curl http://127.0.0.1:8085/v1/models`
from a second terminal. The examples reserve 640 MiB on headless GPU 0
and 1700 MiB on display GPU 1. Pass `--reserve 1700` if GPU 0 drives
the display. On one 24 GiB RX 7900 XTX the 4096 profile used a 22.11 GiB
host arena; leave additional RAM for the server, KV and OS. On two
GPUs, if peer access fails, switch to the one-GPU launcher.

For the long-context profile, append `--max-context 500000 --kv-resident 131072`.
Start with one slot and check available RAM before increasing `--parallel`.

### Optional image input

Use only the [ggml-org Q8_0 projector](https://huggingface.co/ggml-org/NemoChonk-Nano-95B-A7B-Preview-GGUF/blob/main/mmproj-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf)
(about 1.8 GiB). The text weights stay EXL3. Skip this section for
text-only serving. Stop the previous server before restarting with vision.

```sh
PROJ=mmproj-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf
.venv/bin/python -m pip install -U huggingface_hub
.venv/bin/hf download ggml-org/NemoChonk-Nano-95B-A7B-Preview-GGUF "$PROJ" --local-dir "$MODEL"
LLAMA_DIR="$PWD/build-hip-exl3/_deps/strata_llamacpp-src"
cmake -S tools/vision -B build-vision -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DLLAMA_DIR="$LLAMA_DIR" -DSTRATA_VISION_HIP=OFF
cmake --build build-vision --target strata-vision -j4
"$LAUNCH" --model-dir "$MODEL" --vision cpu --mmproj "$MODEL/$PROJ"
```

If you built with `-DSTRATA_GGML_DIR`, set `LLAMA_DIR` to that same
llama.cpp checkout. CPU image encoding uses `strata-vision` without PyTorch.
For GPU encoding and troubleshooting, see the [AMD setup guide](docs/AI_SETUP_EXL3_AMD.md#nemochonk).

### Launcher options

| Setting | NemoChonk launcher |
| --- | --- |
| Context and prefill | `--max-context 65536` (minimum 256). `--prefill 1..8192`; `auto` selects the family default **512**. For long prompts on one RX 7900 XTX, [try `--prefill 4096`](mistral_qwen_comparison/13_prefill_dma.md). |
| KV and streaming | `--kv q8_0` (alias `q8`) by default; `--kv fp32` for full precision. Omit `--kv-resident` for automatic placement, use `0` to disable streaming, or `>=256` with Q8. |
| Drafting | Bundled `--draft mtp --spec 4`; MTP depth capped at 3. Alternative: `--draft suffix`. `--spec 0` disables drafting; supported range `0..7`. |
| Concurrent requests | `--parallel 1..4` (`--slots` and `--batch` are aliases). `--batch-mtp` requires MTP and 2–4 slots. Disk sessions require one slot. |
| Prompt cache | `--prompt-cache 0..64` and `--prompt-cache-every 0..10000000` (defaults `12` and `4096`). |
| Cold experts | `--cpu auto` uses GPU execution for 3.12 bpw, including experts staged from RAM. Only 3.25 bpw supports [CPU expert execution](mistral_qwen_comparison/12_nemochonk_arena_cpu.md). |
| Images | `--vision yes` uses CPU. Select `gpu` or `peer` explicitly for GPU encoding. Use `--mmproj FILE` and `--vision-exe PATH` for `strata-vision`. |
| Sampling | `--temperature 1 --top-p 1 --top-k 0 --min-p 0.005`. Zero disables top-k. |
| Reasoning | `--reasoning-effort none\|low\|high\|max` (checkpoint default or `high`); **`--reasoning-preserve on`** keeps past `[THINK]` blocks by default. Use `off` to omit them or set `chat_template_kwargs.preserve_thinking` per request. |

Omit Qwen's `--resident`, `--expert-cache`, `--experts`, repacking,
PLE, QSA, control-vector and external drafter options. For two GPUs use
`--peer-device 1` instead of `--layer-split`, `--peer-slots` or `--peer-prefill-pipe`.
Expert parallelism is selected automatically on a compatible RDNA3/3.5/4
(`gfx11*`/`gfx12*`) pair and requires a working peer link. `--peer-p2p auto` checks
both directions; `on` still requires verified transfers.

Explicit flags override legacy `STRATA_M5_KV_Q8` and `STRATA_M5_MTP` settings.
With neither flags nor environment overrides, the **direct binary** retains
`--max-context 16384 --kv fp32 --draft suffix` and reserves `640/1700` MiB.
See [native options and measurements](docs/MISTRAL5_HIP.md).

## MiMo-V2.6-Flash-MOPD (Experimental)

Only [vcruz305's MOPD 2.20bpw quant](https://huggingface.co/vcruz305/MiMo-V2.6-Flash-MOPD-EXL3/tree/main/2.20bpw)
was tested:

```sh
./run-mimo-mopd.sh --model-dir /path/to/mimo-2.20bpw --cpu on --repack-in-memory
# Optional: --gpu 0,1 --peer-device 1, or --drafter DIR
```

---

## Benchmarks (`gfx1100`, `2026-12-17`)

Measured on **Linux, ROCm `core-7.14`, AMD Ryzen 9 7950X (16C/32T, AVX-512), 96 GB DDR5**,
with **1× or 2× AMD Radeon RX 7900 XTX (`gfx1100`, 24 GB)** (GPU 0 headless PCIe 4.0 x16,
GPU 1 desktop display behind chipset PCIe 4.0 x4; `1× 16 GB (sim.)` uses `--reserve 8700` to cap usable VRAM to ~15.8 GiB).
All values below are measured averages (`8K–16K` prompt prefill, thinking / coding decode, default `--kv q8_0`).

### Performance Overview

| Model | bpw | GPUs | Prefill | Decode | Drafter |
| --- | ---: | --- | ---: | ---: | --- |
| **Qwen4-35B-A3B** | `3.05` | 1× 24 GB | **4,202 tok/s** | **231 tok/s** | DFlash2 (`--spec 6`) |
| **Qwen4-35B-A3B** | `3.05` | 1× 24 GB | **4,202 tok/s** | **177 tok/s** | MTP (`--spec 3`) |
| **Qwen4-35B-A3B** | `3.05` | 1× 16 GB *(sim.)* | **4,645 tok/s** | **153 tok/s** | MTP (`--spec 3`) |
| **Qwen4-35B-A3B** | `3.05` | 2× 24 GB | **4,213 tok/s** *(7,450 pipe)* | **177 tok/s** | MTP (`--spec 3`) |
| **Qwen4-35B-A3B** | `4.50` | 1× 24 GB | **4,574 tok/s** | **172 tok/s** | MTP (`--spec 3`) |
| **Qwen4-35B-A3B** | `4.50` | 1× 16 GB *(sim.)* | **4,581 tok/s** | **155 tok/s** | MTP (`--spec 3`) |
| **Qwen4-35B-A3B** | `4.50` | 2× 24 GB | **4,492 tok/s** *(7,400 pipe)* | **241 tok/s** | DFlash2 (`--spec 6`) |
| **Qwen4-35B-A3B** | `4.50` | 2× 24 GB | **4,399 tok/s** | **176 tok/s** | MTP (`--spec 3`) |
| **Qwen4-35B-A3B** | `4.50` | 2× 24 GB *(`--parallel 4`)* | **4,400 tok/s** | **200 tok/s** *(4 slots)* | `auto-df2` (`--spec 6`) |
| **Qwen3.8-Flash-Next** | `4.05` | 1× 24 GB | **2,124 tok/s** | **63 tok/s** | DFlash2 (`--spec 6`) |
| **Qwen3.8-Flash-Next** | `4.05` | 1× 24 GB | **2,089 tok/s** | **72 tok/s** | MTP (`--spec 4`) |
| **Qwen3.8-Flash-Next** | `4.05` | 1× 16 GB *(sim.)* | **1,842 tok/s** | **39 tok/s** | DFlash2 (`--spec 6`) |
| **Qwen3.8-Flash-Next** | `4.05` | 2× 24 GB | **2,554 tok/s** | **118 tok/s** | DFlash2 (`--spec 6`) |
| **Qwen3.8-Flash-Next** | `4.05` | 2× 24 GB | **2,432 tok/s** | **101 tok/s** | MTP (`--spec 4`) |
| **Qwen3.8-Flash-Next** | `3.05` | 2× 24 GB | **2,344 tok/s** | **113 tok/s** | DFlash2 (`--spec 4`) |
| **Qwen3.8-Flash-Next** | `3.05` | 2× 24 GB | **2,350 tok/s** | **106 tok/s** | MTP (`--spec 4`) |
| **Qwen3.8-Flash-Next** | `3.05` | 1× 24 GB | **2,158 tok/s** | **87 tok/s** | MTP (`--spec 4`) |
| **Tencent Hy4-Flash** | `3.08` | 2× 24 GB | **1,316 tok/s** | **54 tok/s** | DFly2 (`auto`) |
| **Tencent Hy4-Flash** | `3.08` | 1× 24 GB | **945 tok/s** | **32 tok/s** | DFly2 (`block=3`) |

### Qwen4-35B-A3B EXL3 (`3.05 bpw` & `4.5 bpw`, Bundled MTP `--spec 3`, Direct SSD PLE)

| Quantization | GPUs | Expert Placement | Decode (`tok/s`) | Prefill (`tok/s`) |
| --- | --- | --- | ---: | ---: |
| **`3.05 bpw`** (`3.19 bpw`) | **1× RX 7900 XTX (24 GB)** | 100% in VRAM (`256/256` slots, `0 GiB` RAM) | **162 tok/s** | **5,250 tok/s** |
| **`3.05 bpw`** (`3.19 bpw`) | **1× 16 GB + Display** *(simulated `14.3 GiB` VRAM)* | `182/256` slots + Smart Cold-CPU Hybrid | **139 tok/s** | **4,700 tok/s** |
| **`3.05 bpw`** (`3.19 bpw`) | **2× RX 7900 XTX** | 100% in VRAM (`--peer-prefill-pipe`) | **165 tok/s** | **7,450 tok/s** |
| **`4.5 bpw`** (`4.62 bpw`) | **1× RX 7900 XTX (24 GB)** | Auto VRAM cache + Smart Cold-CPU Hybrid | **148 tok/s** | **4,900 tok/s** |
| **`4.5 bpw`** (`4.62 bpw`) | **1× 16 GB + Display** *(simulated `14.3 GiB` VRAM)* | `123/256` slots + Smart Cold-CPU Hybrid | **125 tok/s** | **4,550 tok/s** |
| **`4.5 bpw`** (`4.62 bpw`) | **2× RX 7900 XTX** | Primary + Overflow Peer in VRAM (`0 GiB` RAM, `--peer-prefill-pipe`) | **162 tok/s** | **7,400 tok/s** |

#### Qwen4-35B-A3B `1M` Context (`1,048,576` tokens, 16-bit FP16 KV + `--kv-resident 131072`) Decode Scaling

| Context Depth | **`3.05 bpw` Decode (`tok/s`)** | **`4.5 bpw` Decode (`tok/s`)** |
| --- | ---: | ---: |
| **`0K` – `4K`** *(100% in VRAM)* | **146 tok/s** | **132 tok/s** |
| **`64K`** *(100% in VRAM)* | **126 tok/s** | **114 tok/s** |
| **`128K`** *(VRAM resident boundary)* | **115 tok/s** | **109 tok/s** |
| **`512K`** *(sparse QSA RAM KV streaming)* | **96 tok/s** | **90 tok/s** |
| **`700K+`** *(sparse QSA RAM KV streaming)* | **87 tok/s** | **82 tok/s** |

### Direct PCIe BAR1 P2P Decode Improvements (`--peer-p2p auto`, 2× RX 7900 XTX)

Startup hardware probe on this topology (`x16` root + chipset `x4`): **BAR1 RTT ~11–14 µs vs host ~53–61 µs**.

| Model & Profile | Host Staging (`--peer-p2p off`) | **Direct BAR1 P2P (`--peer-p2p auto`)** | Speedup |
| --- | ---: | ---: | ---: |
| **Qwen3.8 `3.05 bpw` — 64K** (`168` main + `11,337` peer, MTP, CODE `no-think`) | 94.7 tok/s (`94.4 / 95.0`) | **106.1 tok/s (`105.3 / 106.8`)** | **+12.0%** |
| **Qwen3.8 `3.05 bpw` — 64K** (`168` main + `11,337` peer, MTP, PROSE `no-think`) | 84.8 tok/s (`85.7 / 83.9`) | **93.5 tok/s (`90.7 / 96.2`)** | **+10.2%** |
| **Qwen3.8 `4.05 bpw` — 64K** (`124` main + `8,400` peer, MTP, CODE `no-think`) | 83.2 tok/s (`87.1 / 79.3`) | **98.4 tok/s (`102.5 / 94.2`)** | **+18.2%** |
| **Qwen3.8 `4.05 bpw` — 64K** (`124` main + `8,400` peer, MTP, PROSE `no-think`) | 74.2 tok/s (`75.0 / 73.3`) | **81.5 tok/s (`80.8 / 82.2`)** | **+9.9%** |
| **Qwen3.8 `4.05 bpw` — 250K** (`101` main + `8,525` peer, MTP, CODE `no-think`) | 85.3 tok/s (`87.0 / 83.6`) | **94.7 tok/s (`96.3 / 93.1`)** | **+11.0%** |
| **Qwen3.8 `4.05 bpw` — 250K** (`101` main + `8,525` peer, MTP, PROSE `no-think`) | 72.4 tok/s (`72.1 / 72.6`) | **79.2 tok/s (`79.4 / 78.9`)** | **+9.4%** |
| **Qwen3.8 `4.05 bpw` — Forced-token CLI** (`32 × 4-token` identical windows) | 106.3 tok/s | **114.0 tok/s** | **+7.3%** |
| **Hy4-Flash `3.08 bpw` — 250K** (`139` main + `215` peer/layer, DFly2 `auto`, CODE `no-think`) | 38.7 tok/s (`39.8 / 37.6`) | **43.3 tok/s (`43.2 / 43.3`)** | **+11.8%** |
| **Hy4-Flash `3.08 bpw` — 250K** (`139` main + `215` peer/layer, DFly2 `auto`, PROSE `no-think`) | 36.5 tok/s (`35.1 / 37.9`) | **39.0 tok/s (`38.8 / 39.1`)** | **+6.7%** |
| **Hy4-Flash `3.08 bpw` — 250K** (`139` main + `215` peer/layer, DFly2 `auto`, CODE `thinking`) | 34.7 tok/s | **41.1 tok/s** | **+18.4%** |
| **Hy4-Flash `3.08 bpw` — Fixed block 4** (token-exact, `HY4_ADAPT_SYNC=1`, PROSE) | 43.1 tok/s *(was 40.3)* | **45.6 tok/s** | **+5.7%** *(+13.1% vs prior host)* |

### Qwen3.8-Flash-Next EXL3 Matrix (64K 8-bit KV, 8K prefill chunks, `RESIDENT=all`, `--peer-p2p auto` on 2 GPUs)

| Setup | Drafter | CODE (`r1 / r2` tok/s) | PROSE (`r1 / r2` tok/s) | PP8K Prefill (tok/s) | PP16K Prefill (tok/s) |
| --- | --- | ---: | ---: | ---: | ---: |
| **3.05 bpw — 2 GPUs** (`174` main + `11,337` peer) | EXL3 DFlash2 (`--spec 4`) | **111.5 / 113.1** | **95.4 / 92.3** | **2,170** | **2,344** |
| **3.05 bpw — 2 GPUs** (`168` main + `11,337` peer) | MTP (`--spec 4`) | **105.3 / 106.8** | **90.7 / 96.2** | **2,178** | **2,350** |
| **3.05 bpw — 1 GPU in-RAM Band-8 + CPU help** (`168` main, `HYBRID=3`) | MTP (`--spec 4`) | **86.7 / 87.5** | **77.6 / 77.3** | **1,968** | **2,158** |
| **4.05 bpw — 2 GPUs** (`130` main + `8,489` peer) | EXL3 DFlash2 (`--spec 4`) | **100.2 / 104.8** | **79.9 / 87.4** | **2,192** | **2,394** |
| **4.05 bpw — 2 GPUs** (`125` main + `8,489` peer) | MTP (`--spec 4`) | **99.2 / 101.7** | **89.3 / 84.7** | **2,234** | **2,432** |
| **4.05 bpw — 1 GPU in-RAM Band-8 + CPU help** (`125` main, `HYBRID=3`) | MTP (`--spec 4`) | **71.6 / 71.4** | **63.2 / 62.4** | **1,919** | **2,089** |
| **4.05 bpw — 1 GPU, GPU only** (`125` main, `--cpu off`) | MTP (`--spec 4`) | 64.2 / 63.8 | 53.4 / 56.1 | 1,925 | 2,102 |

### Tencent Hy4-Flash EXL3 (`3.08 bpw`, 32K context, 52 GiB Band-8 RAM arena, `--expert-adapt` on)

| Setup | Drafter | Decode (`tok/s`) | PP8K–PP16K Prefill (`tok/s`) |
| --- | --- | ---: | ---: |
| **Hy4-Flash — 2 GPUs** (`171–175` main + `215` peer/layer) | Bundled GPU DFly2 (`auto 2..6`) | **45.7 – 62.9** CODE / **32.5 – 40.2** PROSE | **1,278 – 1,316** |
| **Hy4-Flash — 2 GPUs** (`180` main + `215` peer/layer) | Serial (`--no-draft`) | 30.6 – 32.9 | 1,277 – 1,316 |
| **Hy4-Flash — 1 GPU + CPU Band-8 + `--expert-adapt`** (`171` main/layer) | Bundled GPU DFly2 (`block=3`) | **30.0 / 33.2** CODE / **23.3 / 29.4** PROSE | **938 – 945** |

---

## Security & Troubleshooting

- The server binds to **`127.0.0.1:8085`** by default. Listening on a LAN/non-local
  interface requires `--host ADDRESS --api-key SECRET`; never expose it without an API key.
- Run `--dry-run` first to verify paths without loading weights.
- Moving a physical display cable between GPUs while Linux is running can throttle ROCm
  clocks/links until reboot; reboot if speeds suddenly drop after moving a monitor.
- When reporting an issue in [nasone32/Strata-EXL3-fork/issues](https://github.com/nasone32/Strata-EXL3-fork/issues),
  include the quant name, CPU, RAM, GPU(s) (`rocminfo`), ROCm version, `--max-context`,
  launch command, and engine log (without API keys or private prompts).

## Credits

Strata and its original backends: [Niko1221/Strata](https://github.com/Niko1221/Strata).
EXL3 integration & batched prefill/windows: [Ryutaku/Strata](https://github.com/Ryutaku/Strata).
EXL3 format & Qwen3.8 quants: [turboderp](https://huggingface.co/turboderp);
Qwen4-35B-A3B YAQA EXL3 quants: [ProCreations](https://huggingface.co/ProCreations);
compressed EXL3 DFlash2 re-encode: [r0b0tlab](https://huggingface.co/r0b0tlab);
Hy4-Flash EXL3 quant: [0xBakeer](https://huggingface.co/0xBakeer); MiMo quant: vcruz305;
RDNA3/RDNA4 `rmtile` prefill performance optimizations (`s_setprio`, `v_perm_b32`, scalar SRD, register residency): [adelj88/rmtile](https://github.com/adelj88/rmtile) ([u/No-Assist-4041](https://www.reddit.com/user/No-Assist-4041/) on Reddit).
See [LICENSE](LICENSE) and each model's license.
