# Strata EXL3

Run **Qwen3.8-Flash-Next EXL3** and **Tencent Hy4-Flash EXL3** on a PC using one or
two AMD graphics cards plus system RAM. Includes a browser chat UI and an OpenAI-
and Anthropic-compatible HTTP API on port `8085`.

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
- CUDA, Windows, Metal, and SYCL are not validated for this fork's EXL3 additions.

---

## Supported Models & Drafters

Download each checkpoint into its own directory. Do not mix shards, n-gram tables,
or `config.json` files from different downloads.

| Model / Drafter | Tested EXL3 Checkpoint | Notes |
| --- | --- | --- |
| **Qwen3.8-Flash-Next** | [EXL3 3.05 bpw (`3.05bpw_h5_ng5`)](https://huggingface.co/turboderp/Qwen3.8-Flash-Next-exl3/tree/3.05bpw_h5_ng5) | ~42.7 GiB routed experts + n-gram table |
| **Qwen3.8-Flash-Next** | [EXL3 4.05 bpw (`4.05bpw_h6_ng6`)](https://huggingface.co/turboderp/Qwen3.8-Flash-Next-exl3/tree/4.05bpw_h6_ng6) | ~56.7 GiB routed experts + n-gram table |
| **Qwen DFlash2 Drafter** *(optional)* | [`Qwen3.8-Flash-Next-DFlash2-EXL3-4.00bpw`](https://huggingface.co/r0b0tlab/Qwen3.8-Flash-Next-DFlash2-EXL3-4.00bpw) | Direct compressed EXL3 block drafter (586 MiB VRAM); alternative to [Qwen MTP](docs/QWEN_MTP.md) |
| **Tencent Hy4-Flash** | [`TandemLLM-Hy4-flash-EXL3-3.0`](https://huggingface.co/0xBakeer/TandemLLM-Hy4-flash-EXL3-3.0) | 3.08 bpw (~51.9 GiB routed experts + 40.9 GB Engram tables); **includes the EXL3 DFly2 drafter & tokenizer** |
| **MiMo-V2.6-Flash-MOPD** *(experimental)* | [EXL3 2.20 bpw only](https://huggingface.co/vcruz305/MiMo-V2.6-Flash-MOPD-EXL3/tree/main/2.20bpw) | Separate experimental engine path |

---

## Build Once

Pointing an AI coding agent at this repo? Tell it to follow
**[docs/AI_SETUP_EXL3_AMD.md](docs/AI_SETUP_EXL3_AMD.md)**.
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

### 2. Build Qwen3.8-Flash-Next EXL3 (`strata` + `exl3_band8_build`)

```sh
cmake -S . -B build-hip-exl3 -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH=/opt/rocm \
  -DSTRATA_ENABLE_HIP=ON -DSTRATA_ENABLE_CUDA=OFF -DSTRATA_BUILD_TESTS=ON \
  -DCMAKE_HIP_ARCHITECTURES=gfx1100   # replace with your gfx11* or gfx12* target
cmake --build build-hip-exl3 --target strata exl3_band8_build -j4
```

*(CMake fetches the pinned llama.cpp source dependency automatically, or pass
`-DSTRATA_GGML_DIR=/path/to/llama.cpp`. Use `-j2` or `-j4` if RAM is tight.)*

Convert the Qwen model's tokenizer once:

```sh
python tools/exl3/tokenizer_to_pack.py --hf /path/to/qwen-exl3 --out /path/to/qwen-exl3/tokenizer
```

### 3. Build Tencent Hy4-Flash EXL3 (`strata-hy4`)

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

**No long environment-variable recipes are needed.** All RDNA3/RDNA4 kernel,
speculative-window, DMA, and prefill optimizations are enabled by default inside
the engines. Ready-made scripts are in the root directory and in [`examples/`](examples/README.md).

### Qwen3.8-Flash-Next EXL3

```sh
# 1 GPU (auto VRAM cache + bounded CPU singleton-miss help):
./run-peer.sh --model-dir /path/to/qwen-3.05bpw --mtp-dir /path/to/mtp/rt

# 1 GPU with the compressed EXL3 DFlash2 drafter instead of MTP:
./run-peer.sh --model-dir /path/to/qwen-4.05bpw \
  --draft dflash2 --dflash2-dir /path/to/Qwen3.8-Flash-Next-DFlash2-EXL3-4.00bpw

# 2 GPUs (primary GPU 0 + peer expert cache on GPU 1, full RAM residency):
./run-peer.sh --model-dir /path/to/qwen-3.05bpw --gpu 0,1 --peer-device 1 --mtp-dir /path/to/mtp/rt
./run-peer-4bpw.sh --model-dir /path/to/qwen-4.05bpw --gpu 0,1 --peer-device 1 --mtp-dir /path/to/mtp/rt

# 2 GPUs with lower pinned-RAM footprint (--resident peer: peer-owned experts live only in peer VRAM):
./examples/qwen-exl3-4bpw-resident-peer.sh --model-dir /path/to/qwen-4.05bpw --mtp-dir /path/to/mtp/rt
```

### Tencent Hy4-Flash EXL3

```sh
# 1 GPU (auto VRAM cache + 52 GiB Band-8 RAM arena + CPU Band-8 overlap + bundled GPU DFly2):
./run-hy4.sh --model-dir /path/to/hy4-flash-exl3

# 2 GPUs (primary GPU 0 + peer GPU 1 + Band-8 RAM arena + bundled GPU DFly2):
./run-hy4-peer.sh --model-dir /path/to/hy4-flash-exl3
```

Open **http://127.0.0.1:8085** in your browser, or connect OpenAI/Anthropic clients
to **http://127.0.0.1:8085/v1** (and **http://127.0.0.1:8085/v1/messages**).
Append `--dry-run` to any launcher to print the resolved JSON configuration without
starting the server, or `--open` to launch the browser when ready.

---

## Smaller GPUs (8–16 GB VRAM) & Lower-RAM PCs

Both engines dynamically size their GPU expert caches to whatever free VRAM remains
above `--reserve` (`--vram-reserve-mib`):

- **8–12 GB GPUs (e.g. RX 7600, RX 7700 XT, RX 9060 XT):**
  - Qwen: pass `--max-context 16384 --prefill 2048 --reserve 1024`
  - Hy4: pass `--max-context 16384 --prefill-batch 1024` (if 0 routed expert slots fit
    in VRAM above the reserve, `strata-hy4` still runs all 42 dense/MLA layers and the
    GPU DFly2 drafter in VRAM while serving routed experts from RAM on the CPU).
- **16 GB GPUs (e.g. RX 7800 XT, RX 9070, RX 9070 XT):**
  - Default `32K`–`64K` context works directly; `--expert-cache auto` fills the remaining VRAM.
- **Display GPU headroom:** Keep `--reserve 2048` (or `--peer-reserve 2048`) on whichever
  card drives your desktop monitor; headless cards can use `--reserve 640` or `768`.
- **Lower system RAM:**
  - Qwen on 2 GPUs: `--resident peer` keeps peer-owned experts only in peer VRAM (~`40.1 GiB`
    instead of `56.7 GiB` pinned RAM at 4.05 bpw with 7,200 peer experts).
  - Qwen (unrepacked, 1 or 2 GPUs): `--resident 0` uses file-backed expert staging.
  - Hy4: `run-hy4.sh` automatically skips `--expert-arena` when under 60 GiB of RAM is
    available (or pass `--no-expert-arena` explicitly).

---

## Optional: Band-8 Expert Packing (Shared CPU + GPU Layout)

Band-8 packing is a lossless, size-preserving tile permutation of only the routed
experts' trellis planes so AVX-512BW CPU workers and RDNA3/RDNA4 GPUs read the
exact same physical memory copy with zero runtime repacking.

### Hy4-Flash EXL3: Automatic (No Disk Pack Needed)

Hy4's `--expert-arena` (enabled automatically on `>= 60 GiB` free RAM) permutes the
20,992 routed experts into Band-8 order directly in RAM during startup. Nothing needs
to be written to disk.

### Qwen3.8-Flash-Next EXL3: Build Once on Disk (Recommended for 1 GPU + CPU Help)

Make sure `exl3_band8_build` is compiled (`cmake --build build-hip-exl3 --target exl3_band8_build`),
then run the CPU-only repack tool:

```sh
# 1. Preview exact payload size and check free disk space (~56.69 GiB for Qwen 4bpw, ~42.6 GiB for 3bpw):
python tools/strata_experts.py repack \
  --model /path/to/qwen-4.05bpw \
  --output /path/to/fast-ssd/qwen-4.05.strata-experts.json \
  --dry-run

# 2. Build the packed store once (writes descriptor JSON + adjacent fingerprint directory):
python tools/strata_experts.py repack \
  --model /path/to/qwen-4.05bpw \
  --output /path/to/fast-ssd/qwen-4.05.strata-experts.json

# 3. Optional integrity check against the source model:
python tools/strata_experts.py validate \
  /path/to/fast-ssd/qwen-4.05.strata-experts.json \
  --model /path/to/qwen-4.05bpw

# 4. Launch 1-GPU Qwen with Band-8 + bounded CPU help:
./run-peer-4bpw.sh --model-dir /path/to/qwen-4.05bpw --cpu on \
  --experts /path/to/fast-ssd/qwen-4.05.strata-experts.json \
  --mtp-dir /path/to/mtp/rt
```

- **Keep the original model directory:** dense weights, norms, the n-gram table, and
  drafters are still read from `--model-dir`.
- **No-disk alternative (`--repack-in-memory`):** if you have >= 64–96 GB RAM but do not
  want a second copy on disk, pass `--repack-in-memory` instead of `--experts FILE`:
  ```sh
  ./run-peer-4bpw.sh --model-dir /path/to/qwen-4.05bpw --cpu on --repack-in-memory
  ```
- **When to use Band-8 on Qwen:** Band-8 + `--cpu on` (`STRATA_EXL3_CPU_HYBRID=3`, AVX-512BW)
  is designed for **1 GPU + CPU assistance** (`+11.9%` CODE / `+11.8%` PROSE measured at 4.05 bpw).
  For **2-GPU Qwen**, keep native unrepacked weights (`--cpu off`).

---

## MiMo-V2.6-Flash-MOPD (Experimental)

Only [vcruz305's MOPD 2.20bpw quant](https://huggingface.co/vcruz305/MiMo-V2.6-Flash-MOPD-EXL3/tree/main/2.20bpw)
was tested. Convert its tokenizer with `tools/exl3/tokenizer_to_pack.py`, then run:

```sh
./run-mimo-mopd.sh --model-dir /path/to/mimo-2.20bpw --cpu on
# Optional: --gpu 0,1 --peer-device 1, --drafter DIR, --experts DESCRIPTOR, or --repack-in-memory
```

---

## Measured Benchmarks (`gfx1100`, 2026-11-29)

Measured on **Linux, ROCm `core-7.14`, AMD Ryzen 9 7950X (16C/32T, AVX-512), 96 GB DDR5**,
with **1× or 2× AMD Radeon RX 7900 XTX (`gfx1100`, 24 GB)** (GPU 0 headless PCIe 4.0 x16,
GPU 1 desktop display chipset PCIe 4.0 x4, P2P off). Greedy (`temperature=0, seed=1234`),
`512` generated tokens on `CODE` and `PROSE` (two warm passes `r1 / r2` shown, startup
excluded, no prompt/prefix cache reuse), plus an `8,192`-token 3-needle fresh prefill (`PP8K`).

### Qwen3.8-Flash-Next EXL3 (64K INT8 KV, 8K prefill chunks, `RESIDENT=all`)

| Setup | Drafter | CODE (`r1 / r2` tok/s) | PROSE (`r1 / r2` tok/s) | PP8K Prefill (tok/s) |
| --- | --- | ---: | ---: | ---: |
| **3.05 bpw — 2 GPUs** (`165` main + `11,200` peer) | MTP (`--spec 4`) | **94.3 / 95.1** | **81.7 / 78.9** | **1,501** |
| **3.05 bpw — 1 GPU** (`165` main, peer off) | MTP (`--spec 4`) | **77.8 / 77.4** | **68.3 / 64.8** | **1,305** |
| **4.05 bpw — 2 GPUs** (`124` main + `8,400` peer) | MTP (`--spec 4`) | **90.5 / 91.2** | **77.6 / 76.4** | **1,539** |
| **4.05 bpw — 2 GPUs** (`124` main + `8,400` peer) | EXL3 DFlash2 (`--spec 4`) | **88.0 / 91.7** | **71.8 / 76.1** | **1,530** |
| **4.05 bpw — 1 GPU Band-8 + CPU help** (`HYBRID=3`) | MTP (`--spec 4`) | **70.9 / 70.6** | **60.5 / 62.7** | **1,288** |
| **4.05 bpw — 1 GPU Band-8, GPU only** (`CPU_TIER=0`) | MTP (`--spec 4`) | 63.3 / 63.6 | 56.1 / 56.1 | 1,291 |

### Tencent Hy4-Flash EXL3 (`3.08 bpw`, 32K context, 52 GiB Band-8 RAM arena)

| Setup | Drafter | Decode (`tok/s`) | PP8K–PP16K Prefill (`tok/s`) |
| --- | --- | ---: | ---: |
| **Hy4-Flash — 2 GPUs** (`175` main + `215` peer/layer) | Bundled GPU DFly2 (`auto 2..6`) | **58.6 – 62.9** | **1,277 – 1,316** |
| **Hy4-Flash — 2 GPUs** (`180` main + `215` peer/layer) | Serial (`--no-draft`) | 30.6 – 32.9 | 1,277 – 1,316 |
| **Hy4-Flash — 1 GPU + CPU Band-8 help** (`171` main/layer) | Bundled GPU DFly2 (`block=3`) | **31.5 – 31.9** CODE / **27.0 – 27.5** PROSE | **945** |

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
EXL3 format & Qwen quants: [turboderp](https://huggingface.co/turboderp);
compressed EXL3 DFlash2 re-encode: [r0b0tlab](https://huggingface.co/r0b0tlab);
Hy4-Flash EXL3 quant: [0xBakeer](https://huggingface.co/0xBakeer); MiMo quant: vcruz305.
See [LICENSE](LICENSE) and each model's license.
