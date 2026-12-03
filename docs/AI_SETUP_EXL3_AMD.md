# EXL3 Setup Guide for AI Coding Agents (AMD ROCm — RDNA3 & RDNA4)

Use this guide when setting up **[nasone32/Strata-EXL3-fork](https://github.com/nasone32/Strata-EXL3-fork)**
for a user on Linux with AMD ROCm GPUs. Do **not** use the upstream GGUF `setup.py`
wizard or prebuilt upstream binaries.

Supported models in this fork:
1. **Qwen3.8-Flash-Next EXL3** (`3.05 bpw` and `4.05 bpw`), with either **MTP** or the
   direct-compressed **EXL3 DFlash2** drafter.
2. **Tencent Hy4-Flash EXL3** (`3.08 bpw` and
   [3.56 bpw](https://huggingface.co/0xBakeer/TandemLLM-Hy4-flash-EXL3-3.5)), with its
   bundled **EXL3 DFly2** drafter, embedded tokenizer, and default-on PCIe-aware
   **`--expert-adapt`** (`strata-hy4` engine). Recommend **`--kv q8_0`** (Hadamard-rotated
   INT8 MLA KV latent + FP16 RoPE) to save ~2.72 GiB VRAM at 500k context with minimal
   perplexity impact (`--kv fp16` remains default when omitted).
3. **MiMo-V2.6-Flash-MOPD EXL3** (`2.20 bpw`, experimental).

All RDNA3/RDNA4 speed optimizations (`fdot2` trellis GEMVs, `DualGU` fused MoE chains,
`16x16x16` WMMA prefill, `SINGLETON_GROUPED`, rank-ordered peer placement, Peer arena,
automatic C++ **PCIe BAR1 peer-to-peer (`--peer-p2p auto`)** with live RTT probing,
FP16 prefill combine, async prefill staging, fast multi-threaded **in-RAM Band-8** packing,
and Hy4 online **`--expert-adapt`**) are **active by default inside the engines**.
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

## Step 3: Expected System RAM Occupation, PCIe Slot Ordering & VRAM Reserves

### 1. System RAM occupation (inform the user and let the user decide!)

Both engines keep their RAM expert arenas **enabled by default** (`--resident all` on Qwen,
`--expert-arena` on Hy4) — nothing automatically forces file-backed mode behind the user's
back. Explain the expected RAM usage below and **let the user decide** whether to keep the
arena in RAM (for example, a 64 GB RAM machine with a slim Linux OS can often fit Hy4's
arena + host copies in RAM!) or pass a lower-RAM opt-out flag:

| Model & Quant | Mode / Flag | Expected System RAM Occupation | Guidance |
| --- | --- | --- | --- |
| **Qwen3.8 `3.05 bpw`** | `--resident all` *(default)* | **~42.7 GiB** pinned arena + ~2–3 GiB host (**~45–46 GiB**) | Fits comfortably on **64 GB+ RAM** (1 or 2 GPUs). |
| **Qwen3.8 `3.05 bpw`** | `--resident peer` *(2 GPUs)* | **~25–30 GiB** pinned arena + ~2–3 GiB host | Peer-owned experts live only in peer VRAM. |
| **Qwen3.8 `3.05 bpw`** | `--resident 0` *(opt-out)* | **~2–4 GiB** process RAM (+ OS page cache) | File-backed staging from SSD; works on **16–32 GB RAM**. |
| **Qwen3.8 `4.05 bpw`** | `--resident all` *(default)* | **~56.7 GiB** pinned arena + ~2–3 GiB host (**~59–60 GiB**) | Best on **72–96 GB+ RAM** (1 or 2 GPUs). |
| **Qwen3.8 `4.05 bpw`** | `--resident peer` *(2 GPUs)* | **~37–41 GiB** pinned arena + ~2–3 GiB host | ~40.1 GiB measured at 7,200 peer slots; fits **64 GB RAM** on 2 GPUs. |
| **Qwen3.8 `4.05 bpw`** | `--resident 0` *(opt-out)* | **~2–4 GiB** process RAM (+ OS page cache) | File-backed staging from SSD (`--cpu off` or native CPU tier). |
| **Hy4-Flash `3.08 bpw`** | `--expert-arena` *(default)* | **~52.3 GiB** Band-8 arena + **~1.4 GiB** host copies (**~54–56 GiB** + OS-paged reads from the 40.9 GB Engram files) | Comfortable on **72–96 GB+ RAM**; also feasible on **64 GB RAM** if the OS is slim — let the user choose! |
| **Hy4-Flash `3.08 bpw`** | `--no-expert-arena` *(opt-out)* | **~1.5–3 GiB** anonymous RAM (+ OS page cache) | Keeps routed experts & Engram tables file-backed on SSD (`--expert-adapt` stays off). |
| **Hy4-Flash `3.56 bpw`** | `--expert-arena` *(default)* | **~60 GiB** Native expert arena alone | Check available RAM for the arena, host weights, OS and Engram page cache. |

### 2. Multi-GPU PCIe slot ordering (`x16` main, `x4` peer) & Automatic BAR1 P2P (`--peer-p2p auto`)

- If different PCIe slot speeds are present, **always assign the GPU in the fastest slot
  (e.g. CPU-attached `x16`) as the main/primary GPU** (first in `--gpu`), and **assign the
  GPU in the slower slot (e.g. chipset `x4`) as the peer GPU** (`--peer-device 1` on Qwen,
  `--peer 1` on Hy4).
- Check the full upstream PCIe bridge path in Step 1 (`current_link_width` all the way to
  the root port): `rocm-smi` often reports endpoint capability `x16` even when an upstream
  chipset bridge restricts the slot to `x4`.
- **Direct PCIe BAR1 P2P is enabled by default (`--peer-p2p auto`, alias `--enable-p2p`)**
  on 2-GPU launches for both `strata` (Qwen) and `strata-hy4` (Hy4):
  - At startup, the C++ engine probes bidirectional peer access, verifies round-trip sentinel
    integrity over BAR1, and measures real `BAR1 RTT` vs `host RTT` on the machine's PCIe
    topology (~3 ms probe).
  - Inspect the startup log for the clear verdict:
    - `P2P active: BAR1 RTT 12.1 us vs host 54.3 us ...` (measured +9% to +18% faster decode
      on 2× RX 7900 XTX across `x16` + chipset `x4`).
    - `P2P disabled (fallback to host): ...` (automatic, zero-intervention fallback to host
      staging when P2P is blocked or slower on that topology).
  - CLI control: `--peer-p2p off|auto|on` (`--enable-p2p` = `auto`). Only if P2P reports
    unavailable and the user *wants* to unlock it, mention enabling **Above 4G Decoding /
    Resizable BAR** in BIOS and booting Linux with `amd_iommu=pt` (never modify GRUB/kernel
    params without asking the user).

### 3. VRAM reserves (`512 MiB` headless vs `1700 MiB` with screen) & 8–16 GB cards

- **Headless GPU (no monitor attached):** use **`--reserve 512`** (or `--peer-reserve 512`).
- **Display GPU (connected to a screen / desktop):** use **`--reserve 1700`** (or
  `--peer-reserve 1700`) so the desktop compositor has plenty of free VRAM.
- **Smaller VRAM cards (8–16 GB, e.g. RX 7600, RX 7700 XT, RX 7800 XT, RX 9060 XT, RX 9070):**
  - Never copy 24 GB slot counts (`124`/`165` main slots or `8400`/`11200` peer slots) onto
    8–16 GB cards. Leave `--expert-cache auto` (and `--peer-slots` unset) so the engine
    sizes to actual free VRAM!
  - On **8–12 GB** cards, lower context & prefill chunk size:
    - Qwen: `--max-context 16384 --prefill 2048 --reserve 512` (`1700` if driving a screen)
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

Build **`strata`** (use `-j2` or `-j4` so HIP compilation does not exhaust RAM):

```sh
cmake -S . -B build-hip-exl3 -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH=/opt/rocm \
  -DSTRATA_ENABLE_HIP=ON -DSTRATA_ENABLE_CUDA=OFF -DSTRATA_BUILD_TESTS=ON \
  -DCMAKE_HIP_ARCHITECTURES=<gfx_target>
cmake --build build-hip-exl3 --target strata -j4
```

*(The Qwen launchers automatically convert `<qwen-exl3>/tokenizer.json` into
`<qwen-exl3>/tokenizer` on first launch, or you can run
`python tools/exl3/tokenizer_to_pack.py --hf /path/to/qwen-exl3 --out /path/to/qwen-exl3`
up front.)*

Optional fast launcher self-test (no GPU or model download needed):

```sh
python tools/test_run_exl3.py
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

## Step 5: Set Up Speculative Decoding (MTP, EXL3 DFlash2, or Bundled DFly2)

Speculative decoding roughly doubles single-stream decode speed and is strongly recommended:

- **Tencent Hy4-Flash EXL3:** **Nothing extra to download or convert.** Its EXL3 DFly2 drafter
  is already inside the Hy4 model directory and is loaded automatically by `run-hy4.sh` /
  `run-hy4-peer.sh` alongside default-on `--expert-adapt`.
- **Qwen3.8-Flash-Next EXL3:** Pick **either** **MTP** (`--mtp-dir`) **or** **EXL3 DFlash2**
  (`--draft dflash2 --dflash2-dir`). Both work with both `3.05 bpw` and `4.05 bpw` Qwen on 1 or
  2 GPUs (ask the user before downloading).

### Qwen Drafter Option 1: Build (or Reuse) the Qwen MTP Runtime (`--mtp-dir`)

This is the **exact same `mtp/rt` runtime folder** created by upstream GGUF Strata's `setup.py`:
- **If the user already has a GGUF Strata install** (for example `~/Strata-data/mtp/rt` containing
  `experts.bin`, `dense.bin`, `dense.txt`, and `draft_vocab.bin`), **reuse that `--mtp-dir`
  directly** — nothing needs to be downloaded again!
- **On a fresh install**, build `mtp/rt` using Strata's MTP tools (do **not** pass the EXL3
  model's quantized `mtp.layers.0` weights to `--mtp-dir`). This downloads only the 31 BF16
  `mtp.*` draft tensors (~4.9 GB) from the original Qwen3.8 checkpoint and packs them into an
  ~0.8 GB `Q2_0` runtime (~6–7 GB temporary disk space during packing).

With `.venv` active and after Step 4A (`cmake` fetches the pinned `llama.cpp/gguf-py` into
`build-hip-exl3/_deps/strata_llamacpp-src/gguf-py`, which the scripts auto-detect; or set
`export STRATA_GGUF_PY=/path/to/llama.cpp/gguf-py`):

```sh
# 1. Fetch & checksum-verify only the 31 BF16 MTP draft tensors (~4.9 GB, resumable):
python tools/mtp_fetch.py fetch --out /path/to/mtp
python tools/mtp_fetch.py verify --out /path/to/mtp

# 2. Pack into a Q2_0 MTP GGUF (~0.8 GB):
python tools/mtp_pack.py --src /path/to/mtp --experts q2_0 --out /path/to/mtp/mtp-q2_0.gguf

# 3. Build the runtime directory (writes experts.bin, dense.bin, dense.txt, draft_vocab.bin):
python tools/mtp_rt.py --gguf /path/to/mtp/mtp-q2_0.gguf --out /path/to/mtp/rt
cp -n data/draft_vocab.bin /path/to/mtp/rt/draft_vocab.bin
```

Once `/path/to/mtp/rt/{experts.bin,dense.bin,dense.txt,draft_vocab.bin}` exist, pass
`--mtp-dir /path/to/mtp/rt` at launch (intermediate `/path/to/mtp/tensors` and `mtp-q2_0.gguf`
can be removed afterward if the user wants to reclaim disk space). See [docs/QWEN_MTP.md](QWEN_MTP.md).

### Qwen Drafter Option 2: Download Compressed EXL3 DFlash2 (`--draft dflash2`)

Download [`r0b0tlab/Qwen3.8-Flash-Next-DFlash2-EXL3-4.00bpw`](https://huggingface.co/r0b0tlab/Qwen3.8-Flash-Next-DFlash2-EXL3-4.00bpw)
(~586 MiB, `config.json` + `model.safetensors`). No conversion step is required — pass
`--draft dflash2 --dflash2-dir /path/to/Qwen3.8-Flash-Next-DFlash2-EXL3-4.00bpw` at launch.

---

## Step 6: Automatic CPU-ISA In-RAM Expert Packing (No Disk Pack Needed!)

The engines automatically inspect CPUID (`AVX-512BW` vs `AVX2`) at startup and permute
routed-expert trellis tiles in memory with **zero extra files on disk**:

- **Hy4-Flash (1 or 2 GPUs):** `--expert-arena` (enabled by default) stages all
  20,992 routed experts in RAM. On the `3.08 bpw` checkpoint, **AVX-512BW CPUs (Zen 4/5)**
  stage `Band-8` (`resident Band-8 RAM arena`), while **AVX2 CPUs without AVX-512BW (Zen 2/3)**
  automatically stage `AVX2-Swz2` group-2 planar tiles (`resident AVX2-Swz2 RAM arena`,
  `2.2×–2.6×` faster cold-RAM K3 CPU expert throughput with `0 MiB` extra RAM, unpermuting
  on the fly during GPU cache fills); the `3.56 bpw` checkpoint uses Native tile order for
  its half-rate K3.5 experts. On both checkpoints, `--expert-adapt` (enabled by default;
  `--no-expert-adapt` opts out) dynamically adapts the profile-seeded VRAM caches during generation.
  *(Tip for 1-GPU setups with a display attached on Linux ROCm: `free VRAM` already subtracts
  open desktop memory, so `--reserve 800 --kv q8_0` is usually plenty of headroom; on 6-core
  AVX2 DDR4 CPUs, also compare `--no-draft` vs DFly2 since 1-token serial decode touches half
  as many cold experts in RAM per step.)*
- **Qwen3.8-Flash-Next on 1 GPU:** `run-peer.sh` and `examples/qwen-exl3-1gpu.sh`
  automatically enable fast 16-thread **in-RAM Band-8 packing** (`--repack-in-memory`) on
  **AVX-512BW** CPUs, and automatically enable `avx2_swz2` with a bounded `2048 MiB` repack
  cache on **AVX2** CPUs.
- **Qwen3.8-Flash-Next on 2 GPUs:** Keep native unrepacked weights with `--cpu off`
  (`examples/qwen-exl3-2gpu-peer.sh` does this automatically).

---

## Step 7: Start & Verify the Server

Always test with `--dry-run` first, then start the server cleanly:

### Qwen3.8-Flash-Next EXL3

```sh
# 1 GPU (fast in-RAM Band-8 + CPU help enabled automatically; pass --reserve 1700 if GPU 0 has a screen):
./examples/qwen-exl3-1gpu.sh --model-dir /path/to/qwen-exl3 --mtp-dir /path/to/mtp/rt --dry-run
./examples/qwen-exl3-1gpu.sh --model-dir /path/to/qwen-exl3 --mtp-dir /path/to/mtp/rt

# Or with the compressed EXL3 DFlash2 drafter instead of MTP:
./examples/qwen-exl3-1gpu.sh --model-dir /path/to/qwen-exl3 \
  --draft dflash2 --dflash2-dir /path/to/Qwen3.8-Flash-Next-DFlash2-EXL3-4.00bpw

# 2 GPUs (fastest PCIe slot first; defaults to --reserve 512 headless main / --peer-reserve 1700 display peer):
./examples/qwen-exl3-2gpu-peer.sh --model-dir /path/to/qwen-exl3 --mtp-dir /path/to/mtp/rt

# Optional: double Qwen's QSA sparse-attention selection budget from 2048 -> 4096 cells/query on long contexts (runtime flag, same binary):
./examples/qwen-exl3-2gpu-peer.sh --model-dir /path/to/qwen-exl3 --mtp-dir /path/to/mtp/rt --qsa-indexer 4096
```

- **Optional `--qsa-indexer 4096` on Qwen:** By default, Qwen3.8-Flash-Next's 12 QSA layers
  select up to `2048` KV cells per query (`attention.indexer.top_k = 2048`). Passing
  `--qsa-indexer 4096` (multiple of 4 in `256..16384`) raises the sparse-attention selection
  budget at runtime in the **same `strata` binary** (no separate `-DSTRATA_QSA_INDEXER_BUDGET`
  build needed), attending to twice as many cells per query once context exceeds 2,048 tokens.

### Tencent Hy4-Flash EXL3

```sh
# 1 GPU (profile-seeded VRAM cache + default-on --expert-adapt + Band-8 RAM arena + bundled GPU DFly2 + rotated Q8_0 KV):
./run-hy4.sh --model-dir /path/to/hy4-flash-exl3 --kv q8_0 --dry-run
./run-hy4.sh --model-dir /path/to/hy4-flash-exl3 --kv q8_0

# 2 GPUs (primary GPU 0 + peer GPU 1 + default-on --peer-p2p auto + --expert-adapt + Band-8 RAM arena + GPU DFly2):
./run-hy4-peer.sh --model-dir /path/to/hy4-flash-exl3 --kv q8_0

# 3.56 bpw checkpoint at 500k context with Hadamard-rotated Q8_0 KV; add --dry-run to inspect first:
./run-hy4-peer.sh --model-dir /path/to/TandemLLM-Hy4-flash-EXL3-3.5 --max-context 500000 --kv q8_0
```

**Encourage `--kv q8_0` on Hy4** (especially for `128k`–`500k` context or 8–24 GB cards):
it applies **signed orthonormal 32-channel Hadamard rotations** across the 512-channel MLA
KV latent before INT8 quantization to suppress channel outliers and reduce perplexity / KL
loss, while keeping the 64-channel RoPE tail in FP16 and accumulation in FP32. At 500,000
tokens of capacity it saves **~2.72 GiB** of main-GPU VRAM (freeing room for ~26 more
resident experts/layer in VRAM). Omit `--kv q8_0` if the user explicitly wants unquantized
FP16 KV (`--kv fp16` remains the default when the flag is omitted).

### Verify HTTP readiness

Wait for `READY` in the log (large RAM arenas take 15–50 seconds to stage — do not kill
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
