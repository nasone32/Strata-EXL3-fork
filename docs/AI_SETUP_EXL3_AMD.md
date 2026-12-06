# EXL3 Setup Guide for AI Coding Agents (AMD ROCm — RDNA3 & RDNA4)

Use this guide when setting up **[nasone32/Strata-EXL3-fork](https://github.com/nasone32/Strata-EXL3-fork)**
for a user on Linux with AMD ROCm GPUs. Do **not** use the upstream GGUF `setup.py`
wizard or prebuilt upstream binaries.

Supported models in this fork:
1. **Qwen4-35B-A3B EXL3** ([`3.05 bpw`](https://huggingface.co/ProCreations/Qwen4-35B-A3B-EXL3-3.05bpw)
   and [`4.5 bpw`](https://huggingface.co/ProCreations/Qwen4-35B-A3B-EXL3-4.5bpw)), with its
   **bundled EXL3 MTP** drafter (`--spec 3` default, tunable via `--spec N`), fast direct-SSD
   128-D PLE n-gram reads (`--ple-io direct`), automatic 100%-VRAM residency when VRAM fits,
   automatic `1M`-context RAM KV streaming (`--kv-resident 131072` default, `65536` for low-VRAM
   cards), and optional experimental 2-GPU chunk pipeline prefill (`--peer-prefill-pipe`).
2. **Qwen3.8-Flash-Next EXL3** (`3.05 bpw` and `4.05 bpw`), with either **MTP** or the
   direct-compressed **EXL3 DFlash2** drafter.
3. **Tencent Hy4-Flash EXL3** (`3.08 bpw` and
   [`3.56 bpw`](https://huggingface.co/0xBakeer/TandemLLM-Hy4-flash-EXL3-3.5)), with its
   bundled **EXL3 DFly2** drafter, embedded tokenizer, and default-on PCIe-aware
   **`--expert-adapt`** (`strata-hy4` engine). Recommend **`--kv q8_0`** (Hadamard-rotated
   INT8 MLA KV latent + FP16 RoPE) to save ~2.72 GiB VRAM at 500k context with minimal
   perplexity impact (`--kv fp16` remains default when omitted).
4. **MiMo-V2.6-Flash-MOPD EXL3** (`2.20 bpw`, experimental).

All RDNA3/RDNA4 speed optimizations (`fdot2` trellis GEMVs, `DualGU` fused MoE chains,
`AllResidentGraph` zero-doorbell capture, `16x16x16` WMMA prefill, rank-ordered overflow-only
peer placement, automatic C++ **PCIe BAR1 peer-to-peer (`--peer-p2p auto`)** with live RTT
probing, fast multi-threaded **in-RAM Band-8 / `Avx2Swz2`** packing, direct `O_DIRECT` SSD PLE
streaming, automatic long-context RAM KV streaming, and Hy4 online **`--expert-adapt`**) are
**active by default inside the engines**.
Keep launch commands short and clean — **never** paste walls of `STRATA_*` or `HY4_*`
environment variables into a user's startup script, and **never** create offline disk
repack files.

---

## Step 1: Inspect the PC Before Changing Anything

1. Run read-only checks first (including PCIe link widths up the bridge chain):
   ```sh
   lscpu | grep -E 'Model name|Thread|Core|avx512bw|avx2'
   free -h
   df -h
   rocminfo | grep -E 'Marketing Name:|^\s*Name:\s*gfx'
   rocm-smi --showproductname --showmeminfo vram
   for d in /sys/class/drm/card[0-9]*/device; do
     cur="$(readlink -f "$d")"
     echo "=== $(basename "$(dirname "$d")"): $(basename "$cur") ==="
     while [[ "$cur" == /sys/devices/pci* && -f "$cur/current_link_width" ]]; do
       echo "  $(basename "$cur"): x$(cat "$cur/current_link_width") @ $(cat "$cur/current_link_speed")"
       cur="$(dirname "$cur")"
     done
   done
   ```
2. Ask the user before installing system packages (`sudo`) or downloading large models
   (33–105 GB). Never delete or overwrite existing models.
3. Check for running GPU workloads and port `8085` (`ss -tlnp | grep 8085`). Do not kill
   unknown user processes.
4. Keep the server bound to **`127.0.0.1`** unless the user explicitly asks for LAN access
   **and** sets `--api-key`.

---

## Step 2: Pick the Right `CMAKE_HIP_ARCHITECTURES` Target

Match the exact `gfx*` name reported by `rocminfo` (do **not** hardcode `gfx1100` on an
RDNA4 or smaller RDNA3 card):

| GPU Family | Cards | `-DCMAKE_HIP_ARCHITECTURES=` |
| --- | --- | --- |
| **RDNA3** | RX 7900 XTX / 7900 XT / 7900 GRE / PRO W7900 | `gfx1100` |
| **RDNA3** | RX 7800 XT / RX 7700 XT / PRO W7800 | `gfx1101` |
| **RDNA3** | RX 7600 / RX 7600 XT | `gfx1102` |
| **RDNA3.5 APU** | Ryzen AI Max+ 395 / Radeon 8060S / 8050S | `gfx1151` |
| **RDNA4** | RX 9070 XT / RX 9070 / Radeon AI PRO R9700 | `gfx1201` |
| **RDNA4** | RX 9060 XT / RX 9060 | `gfx1200` |

*(If the PC mixes two wave32 Radeon generations, pass both separated by a semicolon, e.g.
`-DCMAKE_HIP_ARCHITECTURES="gfx1100;gfx1201"`. Note: `gfx1100` is the maintainer-measured
benchmark target; RDNA4 `gfx1200`/`gfx1201` compiles natively with the RDNA4 WMMA and
`fdot2` intrinsics.)*

If an integrated GPU (`gfx1036` on Ryzen 7000/9000 CPUs) appears as ROCm device 0 in
`rocminfo`, pass discrete GPU ordinals explicitly at launch (e.g. `--gpu 1` or
`--gpu 1,2 --peer-device 1`, or `HIP_VISIBLE_DEVICES=1`).

---

## Step 3: Automatic VRAM / Peer / RAM / KV-Streaming Rules & Reserves

### 1. Automatic VRAM vs RAM expert placement (and expected RAM occupation)

- **When VRAM (within `--reserve`) fits all routed experts:** `strata` automatically keeps **100%
  of routed experts in GPU VRAM** (`0 GiB` RAM expert arena, CPU tier skipped). For example:
  - **Qwen4-35B `3.05 bpw` on 1× 24 GB GPU** (with standard `64K`–`200K` `int8`/`q8_0` KV) fits all
    `40×256` experts (~11.5 GiB) inside VRAM with `0 GiB` expert RAM!
  - **Qwen4-35B `4.5 bpw` on 2× 24 GB GPUs** fits ~`220–226` hottest experts/layer on GPU 0 and
    **only the remaining ~`30–36` overflow experts/layer (~2 GiB)** on Peer GPU 1, using `0 GiB`
    expert RAM!
- **When routed experts exceed VRAM on 1 GPU:** `strata` automatically stages experts into fast
  in-RAM `Band-8` (AVX-512BW) or `Avx2Swz2` (AVX2) with CPU singleton-miss help.
- **Fast SSD N-Gram PLE (`--ple-io direct` default):** On both Qwen4-35B and Qwen3.8, the
  `ngram_embedding.safetensors` table stays on SSD and streams via 64-thread async `O_DIRECT` +
  a 4M-row hot cache (no multi-GB RAM table allocation).
- Explain expected RAM usage below and **let the user decide** if they want a lower-RAM flag:

| Model & Quant | Mode / Flag | Expected System RAM Occupation | Guidance |
| --- | --- | --- | --- |
| **Qwen4-35B `3.05 bpw`** | Auto 100% VRAM *(1× 24 GB+ or 2 GPUs)* | **0 GiB** expert arena (~1.5–2.5 GiB host) | Automatic whenever VRAM + `--reserve` fit all `40×256` experts. |
| **Qwen4-35B `3.05 bpw`** | `--resident all` *(8–16 GB 1 GPU)* | **~11.9 GiB** pinned arena + ~2 GiB host | Fits easily on **32 GB+ RAM** (`--resident 0` on 16 GB RAM). |
| **Qwen4-35B `4.5 bpw`** | Auto 100% VRAM *(2× 24 GB GPUs)* | **0 GiB** expert arena (~1.5–2.5 GiB host) | Automatic when primary + peer VRAM hold all experts. |
| **Qwen4-35B `4.5 bpw`** | `--resident all` *(1× 24 GB GPU)* | **~16.9 GiB** pinned arena + ~2 GiB host | Fits on **32 GB+ RAM** (`--resident 0` on 16 GB RAM; allow ~20 GiB extra if `1M` FP16 KV is mirrored in RAM). |
| **Qwen3.8 `3.05 bpw`** | `--resident all` *(default)* | **~42.7 GiB** pinned arena + ~2–3 GiB host (**~45–46 GiB**) | Fits comfortably on **64 GB+ RAM** (1 or 2 GPUs). |
| **Qwen3.8 `3.05 bpw`** | `--resident peer` *(2 GPUs)* | **~25–30 GiB** pinned arena + ~2–3 GiB host | Peer-owned experts live only in peer VRAM. |
| **Qwen3.8 `3.05 bpw`** | `--resident 0` *(opt-out)* | **~2–4 GiB** process RAM (+ OS page cache) | File-backed staging from SSD; works on **16–32 GB RAM**. |
| **Qwen3.8 `4.05 bpw`** | `--resident all` *(default)* | **~56.7 GiB** pinned arena + ~2–3 GiB host (**~59–60 GiB**) | Best on **72–96 GB+ RAM** (1 or 2 GPUs). |
| **Qwen3.8 `4.05 bpw`** | `--resident peer` *(2 GPUs)* | **~37–41 GiB** pinned arena + ~2–3 GiB host | ~40.1 GiB measured at 7,200 peer slots; fits **64 GB RAM** on 2 GPUs. |
| **Qwen3.8 `4.05 bpw`** | `--resident 0` *(opt-out)* | **~2–4 GiB** process RAM (+ OS page cache) | File-backed staging from SSD (`--cpu off` or native CPU tier). |
| **Hy4-Flash `3.08 bpw`** | `--expert-arena` *(default)* | **~52.3 GiB** Band-8 arena + **~1.4 GiB** host copies (**~54–56 GiB** + OS-paged reads from the 40.9 GB Engram files) | Comfortable on **72–96 GB+ RAM**; also feasible on **64 GB RAM** if the OS is slim — let the user choose! |
| **Hy4-Flash `3.08 bpw`** | `--no-expert-arena` *(opt-out)* | **~1.5–3 GiB** anonymous RAM (+ OS page cache) | Keeps routed experts & Engram tables file-backed on SSD (`--expert-adapt` stays off). |
| **Hy4-Flash `3.56 bpw`** | `--expert-arena` *(default)* | **~60 GiB** Native expert arena alone | Check available RAM for the arena, host weights, OS and Engram page cache. |

### 2. Multi-GPU PCIe slot ordering (`x16` main, `x4` peer), Overflow-Only Peer & BAR1 P2P

- If different PCIe slot speeds are present, **always assign the GPU in the fastest slot
  (e.g. CPU-attached `x16`) as the main/primary GPU** (first in `--gpu`), and **assign the
  GPU in the slower slot (e.g. chipset `x4`) as the peer GPU** (`--peer-device 1` on Qwen,
  `--peer 1` on Hy4).
- Check the full upstream PCIe bridge path in Step 1 (`current_link_width` all the way to
  the root port): `rocm-smi` often reports endpoint capability `x16` even when an upstream
  chipset bridge restricts the slot to `x4`.
- **Overflow-only peer filling:** By default on Qwen (`--peer-device 1`), Peer GPU 1 is populated
  **only** with the ranked experts that did not fit on Primary GPU 0 (if Primary GPU 0 already
  holds `256/256` experts/layer, Peer GPU 1 is left cleanly idle).
- **Direct PCIe BAR1 P2P is enabled by default (`--peer-p2p auto`, alias `--enable-p2p`)**
  on 2-GPU launches for both `strata` and `strata-hy4` (~3 ms startup RTT & integrity probe,
  with automatic host-staging fallback if P2P is blocked or slower).
- **Experimental 2-GPU Chunk Pipeline Prefill (`--peer-prefill-pipe`):** Off by default. If the
  user wants maximum long-prompt prefill throughput on 2 GPUs with plenty of free peer VRAM
  (e.g. `2× 24 GB` running Qwen4-35B, reaching up to ~7,400 tok/s prefill), explain that they
  can opt in by appending **`--peer-prefill-pipe`** (or `STRATA_EXL3_PF_PIPE=1`). It clones the
  upper half of the layers onto Peer GPU 1 for parallel 2-stage BF16 P2P prefill while keeping
  decode on GPU 0 + the BAR1 P2P peer tier.

### 3. VRAM reserves, Long-Context KV Streaming (`--kv-resident`), and 8–16 GB cards

- **Headless GPU (no monitor attached):** use **`--reserve 512`** (or `--peer-reserve 512`).
- **Display GPU (connected to a screen / desktop):** use **`--reserve 1700`** (or
  `--peer-reserve 1700`) so the desktop compositor has plenty of free VRAM.
- **Automatic Long-Context KV-to-RAM Streaming (`--kv-resident`):**
  - If `--max-context` (e.g. `1048576` / `1M` with `--kv fp16` or `--kv q8_0`) exceeds GPU 0's
    available VRAM budget, `strata` automatically enables lossless QSA KV streaming from pinned
    RAM with **`131072` (`128K`)** cells/layer fixed resident in VRAM (`--kv-resident 131072`).
  - **On low-VRAM GPUs (8–16 GB, or tight 24 GB setups):** recommend passing **`--kv-resident 65536`**
    (`64K` fixed resident cells/layer in VRAM) to save ~1 GiB of VRAM for extra resident experts.
- **Smaller VRAM cards (8–16 GB, e.g. RX 7600, RX 7700 XT, RX 7800 XT, RX 9060 XT, RX 9070):**
  - Never hardcode 24 GB slot counts. Leave `--expert-cache auto` (and `--peer-slots` unset).
  - On **8–12 GB** cards, lower context & prefill chunk size unless using `--kv-resident 65536`:
    - Qwen: `--max-context 16384 --prefill 2048 --reserve 512` (`1700` if driving a screen)
    - Hy4: `--max-context 16384 --prefill-batch 1024`
  - **Smart Cold-CPU + Adaptive Hot-GPU Cache (`STRATA_EXL3_SMART_HYBRID=1`, default on) & `--cpu off` A/B:**
    On 1 GPU, `--cpu on` (default) keeps **online GPU `LRU` cache adaptation active** while routing
    cold / speculative-draft (`Draft #1/#2`) singleton misses to the CPU (`HYBRID=4` on AVX-512BW
    Zen 4/5; `HYBRID=2` zero-thrash native AVX2 on Zen 2/3 such as Ryzen 5800X, avoiding any 2 GiB
    repack-cache thrashing) and promoting hot / committed-Token-0 overflow misses into GPU VRAM via
    direct arena DMA. On simulated 16 GB + monitor (`--reserve 1700` equivalent), this measured
    `+10.6%` faster than `--cpu off` on AVX-512 (`123.4` vs `111.6 tok/s` mean on Qwen4 `4.5 bpw`)
    and `+8.4%` faster on simulated AVX2 (`121.0 tok/s`). However, on slower dual-channel DDR4 or
    8–12 GB setups with very high miss rates, **still benchmark both `--cpu on` and `--cpu off` and
    keep whichever measures faster on that PC.**
  - **When updating an existing checkout:** Always run `git pull` **and rebuild the C++ `strata`
    binary** (`cmake --build build-qwen4-exl3-hip --target strata -j4` / `build-hip-exl3`) so C++
    hybrid-cache and kernel improvements take effect alongside Python launcher updates.

---

## Step 4: Build the Engine(s)

Create `.venv` once:

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt -r tools/exl3/requirements.txt
```

### Option A1: Building for Qwen4-35B-A3B EXL3 (`build-qwen4-exl3-hip/strata`)

Build with **`-DSTRATA_QWEN4_35B=ON`** into `build-qwen4-exl3-hip` (`run_exl3.py` automatically
picks `build-qwen4-exl3-hip/strata` whenever `config.json` has `"model_type": "qwen4_moe"`):

```sh
cmake -S . -B build-qwen4-exl3-hip -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH=/opt/rocm \
  -DSTRATA_ENABLE_HIP=ON -DSTRATA_ENABLE_CUDA=OFF -DSTRATA_QWEN4_35B=ON \
  -DCMAKE_HIP_ARCHITECTURES=<gfx_target>
cmake --build build-qwen4-exl3-hip --target strata -j4
```

### Option A2: Building for Qwen3.8-Flash-Next (or MiMo) (`build-hip-exl3/strata`)

```sh
cmake -S . -B build-hip-exl3 -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH=/opt/rocm \
  -DSTRATA_ENABLE_HIP=ON -DSTRATA_ENABLE_CUDA=OFF -DSTRATA_BUILD_TESTS=ON \
  -DCMAKE_HIP_ARCHITECTURES=<gfx_target>
cmake --build build-hip-exl3 --target strata -j4
```

Optional fast launcher self-test (no GPU or model download needed):

```sh
PYTHONPATH=tools python tools/test_run_exl3.py
```

### Option B: Building for Tencent Hy4-Flash EXL3 (`strata-hy4`)

`strata-hy4` builds in seconds without llama.cpp and reads the tokenizer and EXL3 DFly2
drafter directly from the Hy4 checkpoint directory:

```sh
cmake -S . -B build-hy4-exl3-hip -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH=/opt/rocm \
  -DSTRATA_HY4_ONLY=ON -DSTRATA_HY4_EXL3=ON -DSTRATA_ENABLE_HIP=ON \
  -DCMAKE_HIP_ARCHITECTURES=<gfx_target>
cmake --build build-hy4-exl3-hip --target strata-hy4 -j4

# Quick GPU kernel self-test (no model needed):
./build-hy4-exl3-hip/strata-hy4 --self-test-hip
```

---

## Step 5: Speculative Decoding Setup (Bundled MTP, Qwen3.8 MTP / DFlash2, or Hy4 DFly2)

- **Qwen4-35B-A3B EXL3:** **Nothing extra to download.** Both tested EXL3 checkpoints bundle
  quantized `mtp.*` weights. On first launch, `run_exl3.py` automatically extracts them into
  `<model>/mtp-rt` (using `tools/exl3/mtp_exl3_to_rt.py`) and enables MTP with **`--spec 3` by
  default** (measured fastest on Qwen4-35B). Users can tune the speculative verify window size
  at any time by passing **`--spec N`** (e.g. `--spec 2` or `--spec 4`), or disable MTP with
  `--no-mtp`.
- **Tencent Hy4-Flash EXL3:** **Nothing extra to download.** Its EXL3 DFly2 drafter is inside
  the Hy4 model directory and loads automatically alongside default-on `--expert-adapt`.
- **Qwen3.8-Flash-Next EXL3:** Pick **either** **MTP** (`--mtp-dir`) **or** **EXL3 DFlash2**
  (`--draft dflash2 --dflash2-dir`). Reuse an existing `~/Strata-data/mtp/rt` if present, build
  `mtp/rt` once with `tools/mtp_fetch.py` + `tools/mtp_pack.py` + `tools/mtp_rt.py` (see
  [docs/QWEN_MTP.md](QWEN_MTP.md)), or download
  [`r0b0tlab/Qwen3.8-Flash-Next-DFlash2-EXL3-4.00bpw`](https://huggingface.co/r0b0tlab/Qwen3.8-Flash-Next-DFlash2-EXL3-4.00bpw)
  (~586 MiB) and pass `--draft dflash2 --dflash2-dir ...`.

---

## Step 6: Automatic CPU-ISA In-RAM Expert Packing (No Disk Pack Needed!)

The engines inspect CPUID (`AVX-512BW` vs `AVX2`) at startup and permute routed-expert
trellis tiles in memory with **zero extra files on disk**:

- **Qwen4-35B-A3B & Qwen3.8-Flash-Next on 1 GPU:** When routed experts do not all fit in VRAM,
  1-GPU launches automatically enable fast 16-thread **in-RAM Band-8 packing** (`--repack-in-memory`,
  `HYBRID=4` on Qwen4-35B / `HYBRID=3` on Qwen3.8) on **AVX-512BW** CPUs (Zen 4/5), and use
  zero-thrash native **AVX2** kernels (`isa tier 1`, `HYBRID=2`, `SWIZZLE=0`, `0 MiB` repack cache +
  native AVX2 half-bit support) on **AVX2 CPUs such as Zen 2/3 (e.g. Ryzen 5800X)** alongside
  default-on `STRATA_EXL3_SMART_HYBRID=1` (cold/draft misses on CPU + hot misses promoted into the
  adaptive GPU `LRU` cache). On low-VRAM 8–16 GB cards with slow DDR4, still benchmark **`--cpu on`
  vs `--cpu off`** (see Step 3.3). When all routed experts fit in GPU VRAM, RAM packing and the CPU
  tier are skipped automatically.
- **Qwen4-35B-A3B & Qwen3.8-Flash-Next on 2 GPUs:** Keep native unrepacked weights with `--cpu off`
  (`examples/qwen4-35b-exl3-2gpu-peer.sh` and `examples/qwen-exl3-2gpu-peer.sh` do this automatically).
- **Hy4-Flash (1 or 2 GPUs):** `--expert-arena` stages all 20,992 routed experts in RAM (`Band-8`
  on AVX-512BW, `AVX2-Swz2` on AVX2 for `3.08 bpw`, Native for `3.56 bpw`) with default-on
  `--expert-adapt`.

---

## Step 7: Start & Verify the Server

Always test with `--dry-run` first, then start the server cleanly:

### Qwen4-35B-A3B EXL3

```sh
# 1 GPU (pass --reserve 1700 if GPU 0 drives a monitor; bundled MTP --spec 3 & tokenizer auto-built on first run):
./examples/qwen4-35b-exl3-1gpu.sh --model-dir /path/to/Qwen4-35B-A3B-EXL3 --dry-run
./examples/qwen4-35b-exl3-1gpu.sh --model-dir /path/to/Qwen4-35B-A3B-EXL3

# Tune MTP window size (--spec N, default 3) or run 1M context (auto-streams KV from RAM with 128K in VRAM; use --kv-resident 65536 on low-VRAM GPUs):
./examples/qwen4-35b-exl3-1gpu.sh --model-dir /path/to/Qwen4-35B-A3B-EXL3 --spec 4
./examples/qwen4-35b-exl3-1gpu.sh --model-dir /path/to/Qwen4-35B-A3B-EXL3 --max-context 1048576 --kv fp16

# 2 GPUs (fastest PCIe x16 slot first; overflow-only peer + auto BAR1 P2P):
./examples/qwen4-35b-exl3-2gpu-peer.sh --model-dir /path/to/Qwen4-35B-A3B-EXL3

# Optional experimental 2-GPU chunk pipeline prefill:
./examples/qwen4-35b-exl3-2gpu-peer.sh --model-dir /path/to/Qwen4-35B-A3B-EXL3 --peer-prefill-pipe
```

### Qwen3.8-Flash-Next EXL3

```sh
./examples/qwen-exl3-1gpu.sh --model-dir /path/to/qwen-exl3 --mtp-dir /path/to/mtp/rt
./examples/qwen-exl3-2gpu-peer.sh --model-dir /path/to/qwen-exl3 --mtp-dir /path/to/mtp/rt
```

### Tencent Hy4-Flash EXL3

```sh
./run-hy4.sh --model-dir /path/to/hy4-flash-exl3 --kv q8_0
./run-hy4-peer.sh --model-dir /path/to/hy4-flash-exl3 --kv q8_0
```

### Verify HTTP readiness

Wait for `READY` in the log (first-run MTP extraction or RAM arenas take 10–50 seconds — do not
kill and restart prematurely), then test `http://127.0.0.1:8085/v1/models` and `/v1/chat/completions`
with `curl`:

```sh
curl http://127.0.0.1:8085/v1/models
curl -s http://127.0.0.1:8085/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "strata",
    "messages": [{"role": "user", "content": "Reply with OK."}],
    "max_tokens": 32,
    "reasoning_effort": "none"
  }'
```

Hand over to the user:
- Web UI URL: `http://127.0.0.1:8085`
- OpenAI Base URL: `http://127.0.0.1:8085/v1` (Anthropic: `http://127.0.0.1:8085/v1/messages`)
- Exact start command, log file path, and how to stop the server cleanly.
