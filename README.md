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
| **Tencent Hy4-Flash** | [`TandemLLM-Hy4-flash-EXL3-3.5`](https://huggingface.co/0xBakeer/TandemLLM-Hy4-flash-EXL3-3.5) | 3.56 bpw overall; K3.5 routed experts, bundled EXL3 DFly2 drafter and tokenizer |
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

### 2. Build Qwen3.8-Flash-Next EXL3 (`strata`)

```sh
cmake -S . -B build-hip-exl3 -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH=/opt/rocm \
  -DSTRATA_ENABLE_HIP=ON -DSTRATA_ENABLE_CUDA=OFF -DSTRATA_BUILD_TESTS=ON \
  -DCMAKE_HIP_ARCHITECTURES=gfx1100   # replace with your gfx11* or gfx12* target
cmake --build build-hip-exl3 --target strata -j4
```

*(CMake fetches the pinned llama.cpp source dependency automatically, or pass
`-DSTRATA_GGML_DIR=/path/to/llama.cpp`. Use `-j2` or `-j4` if RAM is tight.
The launcher converts the Qwen HuggingFace tokenizer into `<model>/tokenizer`
automatically on first start.)*

**Optional Qwen drafter setup (pick MTP or EXL3 DFlash2 for ~2× faster decode):**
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

**No long environment-variable recipes or offline disk repacks are needed.** All
RDNA3/RDNA4 kernel, speculative-window, DMA, prefill, online adaptation, and fast
in-RAM Band-8 optimizations are enabled by default inside the engines. Ready-made
scripts are in the root directory and in [`examples/`](examples/README.md).

### Qwen3.8-Flash-Next EXL3

```sh
# 1 GPU (auto VRAM cache + fast in-RAM Band-8 + bounded CPU singleton-miss help):
./examples/qwen-exl3-1gpu.sh --model-dir /path/to/qwen-3.05bpw --mtp-dir /path/to/mtp/rt

# 1 GPU with the compressed EXL3 DFlash2 drafter instead of MTP:
./examples/qwen-exl3-1gpu.sh --model-dir /path/to/qwen-4.05bpw \
  --draft dflash2 --dflash2-dir /path/to/Qwen3.8-Flash-Next-DFlash2-EXL3-4.00bpw

# 2 GPUs (primary GPU 0 on fastest PCIe slot + peer GPU 1, full RAM residency):
./examples/qwen-exl3-2gpu-peer.sh --model-dir /path/to/qwen-3.05bpw --mtp-dir /path/to/mtp/rt
./examples/qwen-exl3-2gpu-peer.sh --model-dir /path/to/qwen-4.05bpw --mtp-dir /path/to/mtp/rt

# 2 GPUs with lower pinned-RAM footprint (--resident peer: peer-owned experts live only in peer VRAM):
./examples/qwen-exl3-4bpw-resident-peer.sh --model-dir /path/to/qwen-4.05bpw --mtp-dir /path/to/mtp/rt
```

### Tencent Hy4-Flash EXL3

```sh
# 1 GPU (profile-seeded VRAM cache + online --expert-adapt + 52 GiB Band-8 RAM arena + bundled GPU DFly2):
./run-hy4.sh --model-dir /path/to/hy4-flash-exl3

# 2 GPUs (primary GPU 0 + peer GPU 1 + online --expert-adapt + Band-8 RAM arena + bundled GPU DFly2):
./run-hy4-peer.sh --model-dir /path/to/hy4-flash-exl3

# 3.56 bpw checkpoint with the optional Q8_0 KV cache:
./run-hy4-peer.sh --model-dir /path/to/TandemLLM-Hy4-flash-EXL3-3.5 --max-context 500000 --kv q8_0
```

**FP16 KV is the default for both checkpoints.** Pass `--kv q8_0` to opt in to
Hadamard-rotated INT8 KV latents with FP16 RoPE on GPU. At 500,000 tokens of
capacity it saves about **2.72 GiB** on the main GPU for KV rows.
See [Hy4 KV details and measurements](docs/HY4_FLASH_EXL3.md).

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

Nothing silently downgrades your RAM arena behind your back — `--resident all` (Qwen)
and `--expert-arena` (Hy4) are enabled by default, and **you decide** whether to pass
a lower-RAM flag based on your machine's free memory (`free -h`):

| Model & Quant | Mode / Flag | Expected System RAM Occupation | Notes |
| --- | --- | --- | --- |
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
  **headless GPU**, and **`1700 MiB`** (`--reserve 1700` / `--peer-reserve 1700`) if
  the GPU drives a **monitor / desktop screen**.
- **8–12 GB GPUs (e.g. RX 7600, RX 7700 XT, RX 9060 XT):**
  - Qwen: `--max-context 16384 --prefill 2048 --reserve 512` (`1700` if driving a screen).
  - Hy4: `--max-context 16384 --prefill-batch 1024` (if 0 routed expert slots fit in
    VRAM above the reserve, `strata-hy4` still runs all 42 dense/MLA layers and the
    GPU DFly2 drafter in VRAM while serving routed experts on the CPU).
- **16 GB GPUs (e.g. RX 7800 XT, RX 9070, RX 9070 XT):**
  - Default `32K`–`64K` context works directly; `--expert-cache auto` fills the remaining VRAM.

---

## Automatic In-RAM Band-8 Expert Packing (Zero Disk Files Needed)

Band-8 packing is a lossless, size-preserving tile permutation of the routed experts'
trellis planes so AVX-512BW CPU workers and RDNA3/RDNA4 GPUs read the **exact same
physical memory copy** with zero runtime repacking:

- **Tencent Hy4-Flash EXL3:** `--expert-arena` (enabled by default) stages all 20,992
  routed experts in RAM. The 3.08 bpw checkpoint uses Band-8 (~25 s cold SSD, ~4 s warm);
  the 3.56 bpw checkpoint uses Native tile order for its K3.5 experts.
- **Qwen3.8-Flash-Next EXL3 (1 GPU + CPU help):** Enabled automatically on 1-GPU launches
  (`--repack-in-memory` when AVX-512BW + RDNA3/RDNA4 + `--resident all` are active;
  measured **15.0 s at 3.78 GiB/s** for all 56.72 GiB of Qwen 4.05 bpw across 16 threads,
  giving `+11.9%` CODE / `+11.8%` PROSE decode throughput with **zero extra disk files**).
  Pass `--no-repack-in-memory` to opt out, and keep native weights (`--cpu off`) on 2-GPU Qwen.

---

## MiMo-V2.6-Flash-MOPD (Experimental)

Only [vcruz305's MOPD 2.20bpw quant](https://huggingface.co/vcruz305/MiMo-V2.6-Flash-MOPD-EXL3/tree/main/2.20bpw)
was tested:

```sh
./run-mimo-mopd.sh --model-dir /path/to/mimo-2.20bpw --cpu on --repack-in-memory
# Optional: --gpu 0,1 --peer-device 1, or --drafter DIR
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
| **4.05 bpw — 2 GPUs** (`126` main + `8,513` peer, `PEER_ARENA=1`) | MTP (`--spec 4`) | **91.8 / 89.9** | **77.2 / 79.0** | **1,558** |
| **4.05 bpw — 2 GPUs** (`124` main + `8,400` peer) | EXL3 DFlash2 (`--spec 4`) | **88.0 / 91.7** | **71.8 / 76.1** | **1,530** |
| **4.05 bpw — 1 GPU in-RAM Band-8 + CPU help** (`HYBRID=3`) | MTP (`--spec 4`) | **70.9 / 70.6** | **60.5 / 62.7** | **1,288** |
| **4.05 bpw — 1 GPU in-RAM Band-8, GPU only** (`CPU_TIER=0`) | MTP (`--spec 4`) | 63.3 / 63.6 | 56.1 / 56.1 | 1,291 |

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
EXL3 format & Qwen quants: [turboderp](https://huggingface.co/turboderp);
compressed EXL3 DFlash2 re-encode: [r0b0tlab](https://huggingface.co/r0b0tlab);
Hy4-Flash EXL3 quant: [0xBakeer](https://huggingface.co/0xBakeer); MiMo quant: vcruz305.
See [LICENSE](LICENSE) and each model's license.
