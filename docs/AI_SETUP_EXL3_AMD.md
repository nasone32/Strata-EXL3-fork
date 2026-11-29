# EXL3 Setup Guide for AI Coding Agents (AMD ROCm — RDNA3 & RDNA4)

Use this guide when setting up **[nasone32/Strata-EXL3-fork](https://github.com/nasone32/Strata-EXL3-fork)**
for a user on Linux with AMD ROCm GPUs. Do **not** use the upstream GGUF `setup.py`
wizard or prebuilt upstream binaries.

Supported models in this fork:
1. **Qwen3.8-Flash-Next EXL3** (`3.05 bpw` and `4.05 bpw`), with either **MTP** or the
   direct-compressed **EXL3 DFlash2** drafter.
2. **Tencent Hy4-Flash EXL3** (`3.08 bpw`), with its bundled **EXL3 DFly2** drafter and
   embedded tokenizer (`strata-hy4` engine).
3. **MiMo-V2.6-Flash-MOPD EXL3** (`2.20 bpw`, experimental).

All RDNA3/RDNA4 speed optimizations (`fdot2` trellis GEMVs, `DualGU` fused MoE chains,
`16x16x16` WMMA prefill, `SINGLETON_GROUPED`, rank-ordered peer placement, Peer arena,
FP16 prefill combine, and async prefill staging) are **active by default inside the C++
engines**. Keep launch commands short and clean — **never** paste walls of `STRATA_*`
or `HY4_*` environment variables into a user's startup script.

---

## Step 1: Inspect the PC Before Changing Anything

1. Run read-only checks first:
   ```sh
   lscpu | grep -E 'Model name|Thread|Core|avx512bw|avx2'
   free -h
   df -h
   rocminfo | grep -E 'Marketing Name:|^\s*Name:\s*gfx'
   rocm-smi --showproductname --showmeminfo vram
   ```
2. Ask the user before installing system packages (`sudo`) or downloading large models
   (50–105 GB). Never delete or overwrite existing models.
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

## Step 3: Pick Model, Residency & Topology by RAM and VRAM

Use **available** RAM (`MemAvailable` in `/proc/meminfo`), not just installed RAM:

| Available System RAM | Recommended Choice |
| --- | --- |
| **>= 72 GiB free** | Qwen `4.05 bpw` (`~56.7 GiB` arena), Qwen `3.05 bpw` (`~42.7 GiB` arena), or Hy4-Flash `3.08 bpw` (`~52 GiB` Band-8 arena). Full RAM residency works cleanly. |
| **56 – 71 GiB free** | Qwen `3.05 bpw` (`--resident all`), Qwen `4.05 bpw` on 2 GPUs with `--resident peer` (~`40.1 GiB` peer-complement RAM), or Hy4-Flash with `--no-expert-arena`. |
| **< 56 GiB free** | Qwen `3.05 bpw` with `--resident 0` (file-backed staging), or Hy4-Flash with `--no-expert-arena` (experts stay mmap'd on SSD). |

**GPU ordering on 2-GPU systems:**
- Put the card with the **fastest PCIe link** (CPU-attached PCIe x16, ideally headless)
  first in `--gpu`, and the display/chipset card second (`--peer-device 1` on Qwen,
  `--peer 1` on Hy4). Do not trust `rocm-smi` PCIe width reports blindly — chipset slots
  can report x16 capability while running at x4.
- Keep `--reserve 2048` (or `--peer-reserve 2048`) on whichever GPU drives a desktop
  display; headless GPUs only need `--reserve 640` or `768`.

**Smaller VRAM cards (8–16 GB, e.g. RX 7600, RX 7700 XT, RX 7800 XT, RX 9060 XT, RX 9070):**
- Never copy 24 GB slot counts (`124`/`165` main slots or `8400`/`11200` peer slots) onto
  8–16 GB cards. Leave `--expert-cache auto` (and `--peer-slots` unset) so the engine
  sizes to actual free VRAM!
- On **8–12 GB** cards: lower context & prefill chunk size:
  - Qwen: `--max-context 16384 --prefill 2048 --reserve 1024`
  - Hy4: `--max-context 16384 --prefill-batch 1024` (`strata-hy4` gracefully uses `0`
    VRAM expert slots and runs routed experts on CPU if VRAM only fits the ~5.4 GiB
    dense/MLA/DFly2 weights).

---

## Step 4: Build the Engine(s)

Create `.venv` once:

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt -r tools/exl3/requirements.txt
```

### Option A: Building for Qwen3.8-Flash-Next (or MiMo)

Build **`strata`** (the main engine) and **`exl3_band8_build`** (the CPU-only offline
repack helper). Use `-j2` or `-j4` so HIP compilation does not exhaust RAM:

```sh
cmake -S . -B build-hip-exl3 -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH=/opt/rocm \
  -DSTRATA_ENABLE_HIP=ON -DSTRATA_ENABLE_CUDA=OFF -DSTRATA_BUILD_TESTS=ON \
  -DCMAKE_HIP_ARCHITECTURES=<gfx_target>
cmake --build build-hip-exl3 --target strata exl3_band8_build -j4
```

Convert the Qwen model's HuggingFace tokenizer once:

```sh
python tools/exl3/tokenizer_to_pack.py --hf /path/to/qwen-exl3 --out /path/to/qwen-exl3/tokenizer
```

Optional fast launcher self-tests (no GPU or model download needed):

```sh
python tools/test_run_exl3.py
python tools/test_strata_experts.py
```

### Option B: Building for Tencent Hy4-Flash EXL3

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

## Step 5: Optional Band-8 Expert Packing Instructions

Band-8 packing rearranges routed-expert trellis tiles so AVX-512BW CPU workers and
RDNA3/RDNA4 GPUs share a single physical memory layout.

- **Hy4-Flash:** Nothing to pack on disk! `--expert-arena` (automatic when >= 60 GiB RAM
  is available) permutes into Band-8 in RAM at startup.
- **Qwen on 2 GPUs:** Do **not** pack. Native unrepacked weights with `--cpu off` are
  recommended and fastest on dual GPUs.
- **Qwen on 1 GPU + AVX-512BW CPU:** Band-8 + `--cpu on` gives ~`+12%` higher decode
  throughput by offloading up to 3 singleton cold misses per layer to the CPU.

To produce a persistent Band-8 packed artifact on disk for 1-GPU Qwen:

```sh
# 1. Check required disk space first (~56.7 GiB for 4.05 bpw, ~42.6 GiB for 3.05 bpw):
python tools/strata_experts.py repack \
  --model /path/to/qwen-4.05bpw \
  --output /path/to/ssd/qwen-4.05.strata-experts.json \
  --dry-run

# 2. Run the offline CPU-only repack (reusable across launches by fingerprint):
python tools/strata_experts.py repack \
  --model /path/to/qwen-4.05bpw \
  --output /path/to/ssd/qwen-4.05.strata-experts.json

# 3. Validate the descriptor against the source model:
python tools/strata_experts.py validate \
  /path/to/ssd/qwen-4.05.strata-experts.json \
  --model /path/to/qwen-4.05bpw
```

Always pass the **`.strata-experts.json` descriptor file** to `--experts` (never the raw
`payload.bin` or hex directory), and **keep the original `--model-dir`** (dense weights,
norms, n-gram embeddings, and drafters are still read from the original model directory).
If disk space is tight but >= 72 GiB RAM is free, use `--repack-in-memory` instead of
building a disk file (note that startup will take longer on every launch).

---

## Step 6: Start & Verify the Server

Always test with `--dry-run` first, then start the server cleanly:

### Qwen3.8-Flash-Next EXL3

```sh
# 1 GPU (native or with Band-8 --experts):
./examples/qwen-exl3-1gpu.sh --model-dir /path/to/qwen-exl3 --mtp-dir /path/to/mtp/rt --dry-run
./examples/qwen-exl3-1gpu.sh --model-dir /path/to/qwen-exl3 --mtp-dir /path/to/mtp/rt

# Or with the compressed EXL3 DFlash2 drafter instead of MTP:
./examples/qwen-exl3-1gpu.sh --model-dir /path/to/qwen-exl3 \
  --draft dflash2 --dflash2-dir /path/to/Qwen3.8-Flash-Next-DFlash2-EXL3-4.00bpw

# 2 GPUs (primary + peer expert offload):
./examples/qwen-exl3-2gpu-peer.sh --model-dir /path/to/qwen-exl3 --mtp-dir /path/to/mtp/rt
```

### Tencent Hy4-Flash EXL3

```sh
# 1 GPU (auto VRAM cache + Band-8 RAM arena + CPU Band-8 overlap + bundled GPU DFly2):
./run-hy4.sh --model-dir /path/to/hy4-flash-exl3 --dry-run
./run-hy4.sh --model-dir /path/to/hy4-flash-exl3

# 2 GPUs (primary GPU 0 + peer GPU 1 + Band-8 RAM arena + bundled GPU DFly2):
./run-hy4-peer.sh --model-dir /path/to/hy4-flash-exl3
```

### Verify HTTP readiness

Wait for `READY` in the log (large RAM arenas take 30–90 seconds to stage — do not kill
and restart prematurely), then test:

```sh
curl http://127.0.0.1:8085/v1/models
curl http://127.0.0.1:8085/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"strata","messages":[{"role":"user","content":"Say hello in one sentence."}],"max_tokens":64,"reasoning_effort":"none"}'
```

Hand over to the user:
- Web UI URL: `http://127.0.0.1:8085`
- OpenAI Base URL: `http://127.0.0.1:8085/v1` (Anthropic: `http://127.0.0.1:8085/v1/messages`)
- Exact start command, log file path, and how to stop the server cleanly.
