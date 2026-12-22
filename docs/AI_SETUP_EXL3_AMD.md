# EXL3 Setup Guide for AI Coding Agents (AMD ROCm — RDNA3 & RDNA4)

Use this guide when setting up **[nasone32/Strata-EXL3-fork](https://github.com/nasone32/Strata-EXL3-fork)**
for a user on Linux with AMD ROCm GPUs. Do **not** use the upstream GGUF `setup.py`
wizard or prebuilt upstream binaries.

For native Windows AMD HIP, use [AI_SETUP_EXL3_WINDOWS.md](AI_SETUP_EXL3_WINDOWS.md).

**For NemoChonk, read [NemoChonk](#nemochonk) before following the Qwen
instructions.** Use the common hardware checks and Qwen3.8 build. The
NemoChonk section covers model files, launch flags and exceptions.

Supported models in this fork:
1. **Qwen4-35B-A3B EXL3** ([`3.05 bpw`](https://huggingface.co/ProCreations/Qwen4-35B-A3B-EXL3-3.05bpw)
   and [`4.5 bpw`](https://huggingface.co/ProCreations/Qwen4-35B-A3B-EXL3-4.5bpw)), with its
   **bundled EXL3 MTP** drafter (`--spec 3` default, tunable via `--spec N`), fast direct-SSD
   128-D PLE n-gram reads (`--ple-io direct`), Hadamard-rotated **`--kv q8_0`** by default,
   automatic 100%-VRAM residency when VRAM fits, automatic `1M`-context RAM KV streaming
   (`--kv-resident` auto-sized across `131072` / `65536` / `32768`), multi-slot `--parallel 2..8`,
   optional experimental 2-GPU chunk pipeline prefill (`--peer-prefill-pipe`), and highly
   experimental `--experts 16` (`1..32`, optionally paired with `--token-alpha`).
2. **Qwen3.8-Flash-Next EXL3** (`3.05 bpw` and `4.05 bpw`), with Hadamard-rotated **`--kv q8_0`**
   by default, automatic long-context `--kv-resident`, multi-slot `--parallel 2..8` (with MTP),
   and either **MTP** or the direct-compressed **EXL3 DFlash2** drafter.
3. **Tencent Hy4-Flash EXL3** (`3.08 bpw` and
   [`3.56 bpw`](https://huggingface.co/0xBakeer/TandemLLM-Hy4-flash-EXL3-3.5)), with its
   bundled **EXL3 DFly2** drafter, embedded tokenizer, and default-on PCIe-aware
   **`--expert-adapt`** (`strata-hy4` engine). Recommend **`--kv q8_0`** (Hadamard-rotated
   8-bit MLA KV latent + FP16 RoPE) to save ~2.72 GiB VRAM at 500k context with minimal
   perplexity impact (`--kv fp16` remains default on Hy4 when omitted).
4. **MiMo-V2.6-Flash-MOPD EXL3** (`2.20 bpw`, experimental).
5. **[NemoChonk Nano 95B-A7B Preview EXL3-INT8](#nemochonk)** (`--revision 3.25bpw`, `--family mistral5`).

All RDNA3/RDNA4 speed optimizations (`fdot2` trellis GEMVs, `DualGU` fused MoE chains,
`AllResidentGraph` zero-doorbell capture, `16x16x16` WMMA prefill, rank-ordered automatic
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
  - **Qwen4-35B `3.05 bpw` on 1× 24 GB GPU** (with standard `64K`–`200K` `q8_0` KV) fits all
    `40×256` experts (~11.5 GiB) inside VRAM with `0 GiB` expert RAM!
  - **Qwen4-35B `4.5 bpw` on 2× 24 GB GPUs** can keep all experts in VRAM. With
    `--peer-balance off`, GPU 0 held about `220–226` experts per layer and GPU 1
    held the remaining `30–36` on the tested pair. See Step 3.2 for balanced placement.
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

- **Setup agent check — Qwen4-35B `3.05 bpw` on a 24 GB card (`0 GiB` 100%-VRAM vs RAM-backed):**
  Measured on `1× RX 7900 XTX` (`qwen4-35B-exl3-3bpw`): automatic 100%-VRAM (`0 GiB` RAM arena)
  saves ~`18 GiB` of host RAM and decodes ~`14%` faster (`130.3` greedy / `177.1 tok/s` thinking,
  `231.0 tok/s` with DFlash2), whereas RAM-backed direct DMA gives ~`11%` faster 8k prefill
  (`~4,645–4,692 tok/s` vs `~4,190 tok/s`) at the cost of pinning host RAM and slightly slower
  decode (`114.5–119.1` greedy / `153.1 tok/s` thinking).
  **When configuring Qwen4 `3.05 bpw` on a 24 GB card, benchmark both modes** (default 100%-VRAM
  `0 GiB` arena vs RAM-backed — for example via a higher `--reserve` — comparing 8k prefill and
  decode) **and show the user the measured performance and RAM compromise** so they can pick their
  preferred mode.

### 2. Multi-GPU PCIe slot ordering (`x16` main, `x4` peer), Peer Balancing & BAR1 P2P

- If different PCIe slot speeds are present, **always assign the GPU in the fastest slot
  (e.g. CPU-attached `x16`) as the main/primary GPU** (first in `--gpu`), and **assign the
  GPU in the slower slot (e.g. chipset `x4`) as the peer GPU** (`--peer-device 1` on Qwen,
  `--peer 1` on Hy4).
- Check the full upstream PCIe bridge path in Step 1 (`current_link_width` all the way to
  the root port): `rocm-smi` often reports endpoint capability `x16` even when an upstream
  chipset bridge restricts the slot to `x4`.
- **Qwen4-35B expert placement (`--peer-balance auto|on|off|PERCENT`):**
  - Omit the option for `auto` (default). On any compatible two-GPU RDNA3/3.5/4 pair
    (single slot, BAR1 P2P, automatic cache sizing, complete expert profile), `auto`
    automatically tries a **50/50 split (128 experts per layer on each GPU)** whenever
    both cards have enough VRAM within reserves — including when GPU 0 alone could hold
    all experts (measured on `2× RX 7900 XTX` at both `65K/8192` and `16K/2048` with
    MTP and DFlash2).
  - `off` disables balancing (fills GPU 0 first and sends only overflow to GPU 1).
    `on` and `--peer-balance 50` explicitly request the 50/50 split. A number from `1` to
    `75` requests the percentage of experts per layer on GPU 1, rounded to the nearest
    expert. When all experts fit across both GPUs, this assignment stays fixed
    during decode. GPU 0 keeps the hottest ranks from the startup profile.
    Equal expert counts do not guarantee equal work. For a slower peer, benchmark
    `--peer-balance 30` against `off` with the same
    prompts, drafter and context before selecting a setting.
  - All recent Qwen3.8, Qwen4 and NemoChonk RDNA3/3.5/4 decode/prefill optimizations
    (split MMVQ reductions, cached GR down projection, ordered P2P DMA, scratch
    promotion protection, NemoChonk HIP Graphs, native Dense6, wave2 GDP, and shared-expert
    overlap) are **enabled automatically by default on every supported RDNA3, RDNA3.5 and
    RDNA4 WMMA target** (`gfx1100`, `gfx1101`, `gfx1102`, `gfx1103`, `gfx1150`, `gfx1151`,
    `gfx1200`, `gfx1201`). Maintainer benchmarks were measured on RX 7900 XTX (`gfx1100`);
    set `STRATA_EXL3_RDNA_FAST=0` (or per-kernel `=0` switches) to opt out if an unmeasured
    card needs the previous path.
  - Keep both VRAM reserves intact. If all experts already fit on GPU 0, the peer can
    stay idle in overflow mode (`--peer-balance off`). If the 50/50 split cannot fit,
    allocation fails or P2P is unavailable, the engine falls back to the original placement.
    Check `Qwen4 P2P balance`, `peer subset` and `P2P active` in the startup log,
    then check `peer summary` for actual routed rows at shutdown.
- **Direct PCIe BAR1 P2P is enabled by default (`--peer-p2p auto`, alias `--enable-p2p`)**
  on 2-GPU launches for both `strata` and `strata-hy4` (~3 ms startup RTT & integrity probe,
  with automatic host-staging fallback if P2P is blocked or slower).
- **Experimental 2-GPU Chunk Pipeline Prefill (`--peer-prefill-pipe`):** Off by default. If the
  user wants maximum long-prompt prefill throughput on 2 GPUs with plenty of free peer VRAM
  (e.g. `2× 24 GB` running Qwen4-35B, reaching up to ~7,400 tok/s prefill), explain that they
  can opt in by appending **`--peer-prefill-pipe`** (or `STRATA_EXL3_PF_PIPE=1`). It clones the
  upper half of the layers onto Peer GPU 1 for parallel 2-stage BF16 P2P prefill while keeping
  decode on GPU 0 + the BAR1 P2P peer tier. When enabling `--peer-prefill-pipe` on Qwen4, bump
  `--reserve` to **`1024`** to avoid low-VRAM driver-paging warnings.

### 3. VRAM reserves, Long-Context KV Streaming (`--kv-resident`), and 8–16 GB cards

- **Headless GPU (no monitor attached):**
  - **Qwen4-35B & Hy4-Flash:** use **`--reserve 512`** (or `--peer-reserve 512`; Qwen4 never warned
    at `512`). When enabling `--peer-prefill-pipe` on 2-GPU Qwen4, bump `--reserve` to **`1024`**.
  - **Qwen3.8-Flash-Next:** use **`--reserve 640`** (and `--peer-reserve 512` on a headless peer).
    Measured on `2× RX 7900 XTX` with Qwen3.8 `4.05 bpw`: `--reserve 512` left only `131 MiB` free
    on GPU 0 during an 8k prompt and triggered `#2065` driver-paging warnings, whereas `--reserve 640`
    cleared the warning on 1 GPU with no speed loss. On 2-GPU Qwen3.8 under tight VRAM, bump
    `--reserve` to **`1024`** to avoid low-VRAM paging warnings.
- **Display GPU (connected to a screen / desktop):** use **`--reserve 1700`** (or
  `--peer-reserve 1700`) so the desktop compositor has plenty of free VRAM.
- **Automatic Long-Context KV-to-RAM Streaming (`--kv-resident`):**
  - Without `--kv-resident`, `strata` automatically sizes QSA KV streaming whenever `--max-context`
    (above `32768`, including any `--parallel` slots) would leave too little VRAM on GPU 0 for a
    healthy expert cache. Assuming free system RAM can hold the full-context KV copy (plus `4 GiB`
    headroom), it picks the largest of `131072`, `65536`, or `32768` resident cells/layer in VRAM
    that preserves expert-cache room (while `32–48 GB` cards or shorter contexts automatically keep
    larger or full KV in VRAM).
  - Pass **`--kv-resident N`** explicitly (for example `131072`, `65536`, or `32768`) whenever the
    user wants to pin a specific VRAM KV window.
- **`--kv` formats on Qwen EXL3:**
  - **`--kv q8_0` (default, alias `q8`):** 8-bit K/V with per-64 FP16 scales stored through a
    256-dim Walsh-Hadamard rotation — half the memory of `fp16` while dispersing outlier channels.
    This is the default whenever the user wants a leaner KV cache.
  - **`--kv fp16`:** 16-bit K/V (2× the memory of `q8_0`).
  - **`--kv k8v4` and `--kv q4_0`:** Even smaller KV footprints per token (`k8v4` pairs 8-bit K
    with Hadamard-rotated 4-bit V; `q4_0` uses Hadamard-rotated 4-bit K and V) when VRAM per slot
    or context is tight.
  - Conversation caches record the KV format and rotation automatically, so caches saved under
    another format are never mixed.
- **Smaller VRAM cards (8–16 GB, e.g. RX 7600, RX 7700 XT, RX 7800 XT, RX 9060 XT, RX 9070):**
  - Never hardcode 24 GB slot counts. Leave `--expert-cache auto` (and `--peer-slots` unset).
  - On **8–12 GB** cards, lower context & prefill chunk size unless using `--kv-resident 65536`:
    - Qwen4-35B: `--max-context 16384 --prefill 2048 --reserve 512` (`1700` if driving a screen)
    - Qwen3.8: `--max-context 16384 --prefill 2048 --reserve 640` (`1700` if driving a screen)
    - Hy4: `--max-context 16384 --prefill-batch 1024`
  - **Smart Cold-CPU + Adaptive Hot-GPU Cache (`STRATA_EXL3_SMART_HYBRID=1`, default on) & `--cpu off` A/B:**
    On 1 GPU, `--cpu on` (default) keeps **online GPU `LRU` cache adaptation active** while routing
    cold / speculative-draft (`Draft #1/#2`) singleton misses to the CPU (`HYBRID=4` on AVX-512BW
    Zen 4/5; `HYBRID=2` zero-thrash `Avx2Swz2` on AVX2-only CPUs such as Zen 2/3, avoiding any 2 GiB
    repack-cache thrashing) and promoting hot / committed-Token-0 overflow misses into GPU VRAM via
    direct arena DMA. On simulated 16 GB + monitor (`--reserve 1700` equivalent), this measured
    `+10.6%` faster than `--cpu off` on AVX-512 (`123.4` vs `111.6 tok/s` mean on Qwen4 `4.5 bpw`)
    and `+8.4%` faster on simulated AVX2 (`121.0 tok/s`).
  - **Setup agent check — AVX2-only CPUs (no AVX-512BW): `--cpu on` (`Avx2Swz2`) vs `--cpu off`:**
    Measured with simulated AVX2 (`STRATA_EXL3_CPU_MAX_ISA=avx2` on `1× RX 7900 XTX`):
    `STRATA_QWEN_AVX2_SWZ2=memory` ran cleanly with zero crashes across Qwen4 `3.05 bpw`, Qwen4
    `4.5 bpw`, and Qwen3.8 `4.05 bpw`, **but** an `Avx2Swz2` arena cannot use direct GPU DMA during
    prefill (`−22%` prefill on Qwen3.8 1-GPU: `1,640` vs `2,101 tok/s`), and on a fast PCIe 4.0 x16
    24 GB card pure GPU SDMA (`--cpu off`: `47.8` greedy / `43.9 tok/s` thinking) beat AVX2 CPU help
    (`40.9 / 40.9 tok/s`) on Qwen3.8. Conversely, on a tighter simulated 16 GB card (`--reserve 8700`)
    on Qwen4 `3.05 bpw`, AVX2 `--cpu on` (`116.1 tok/s` greedy) slightly beat `--cpu off`
    (`114.5 tok/s`).
    **On any AVX2-only (non-AVX-512BW) PC — and on slower dual-channel DDR4 or 8–12 GB setups —
    benchmark both `--cpu on` (auto `Avx2Swz2`) and `--cpu off` (pure GPU SDMA) on the user's actual
    PCIe bus and RAM speed, and show the user the prefill/decode compromise before locking in the
    launcher.**
  - **When updating an existing checkout:** Always run `git pull` **and rebuild the C++ `strata`
    binary** (`cmake --build build-qwen4-exl3-hip --target strata -j4` / `build-hip-exl3`) so C++
    hybrid-cache and kernel improvements take effect alongside Python launcher updates.

### 4. Several requests at once (`--parallel N`)

Offer this when the user runs a coding agent that starts sub-agents in the background (opencode and
similar), or wants several chats answered at the same time. Otherwise leave it off: by default the
server answers one request at a time and the others wait in a queue.

- **What it does:** With `--parallel N` (2..8; `--slots N` and `--batch N` are the same flag) the
  engine keeps up to N conversations open and decodes them together. Each one is slower than a
  request on its own; together they produce more. A request on its own keeps the fast single-request
  path. The launcher writes `"parallel": N` into the server config and adds `--batch-mtp` when MTP is
  active, so every slot still verifies a draft token per pass (`--no-batch-mtp` turns that off). The
  client needs no setting: it is the same OpenAI / Anthropic API, with requests sent at the same time.
- **What a slot costs:** every slot is a whole extra conversation state. Its VRAM comes out of what
  the expert cache would otherwise hold, and with `--kv-resident` each slot also keeps its KV cache
  in pinned system RAM. Measured on RX 7900 XTX (24 GB), Qwen4-35B-A3B EXL3, 2026-12-08:

  | Launch | Per slot | Result | Experts |
  | --- | --- | --- | --- |
  | 2 GPUs, `4.5 bpw`, `--parallel 4 --max-context 250000 --kv q8_0 --kv-resident 131072` | `1.72 GiB` of VRAM on GPU 0 | `6.90 GiB` for 4 slots; the whole server used `23 GiB` of system RAM (`8.8 GiB` were in use before launch) | `100/256` per layer on GPU 0, `156/256` on the peer GPU (about `220` stay on GPU 0 without slots); still `0 GiB` expert RAM |
  | 1 GPU, `4.5 bpw`, `--parallel 2 --max-context 65536 --kv q8_0` | not measured separately | 2 slots | `182/256` in VRAM, the rest from RAM (Band-8) and the CPU |
  | 1 GPU, `3.05 bpw`, `--parallel 2 --max-context 125000 --kv q4_0`, and `--parallel 4 --max-context 65536 --kv q4_0` | not measured separately | 2 and 4 slots | all `256/256` stayed in VRAM (`0 GiB` expert RAM) |

  The engine sizes the expert cache after allocating the slots. On the primary GPU, its reserve budget
  with `--parallel` is `1,024 MiB` or `--reserve`, whichever is larger. Without `--parallel`, it uses
  `--reserve` (at least `512 MiB`) plus `384 MiB` for the decode graphs.
  On a card that drives a display keep `--reserve 1700`; measured that way with `4.5 bpw` and `64K`
  context, `1,546 MiB` of VRAM stayed free with everything loaded and two slots, against `1,702` to
  `1,946 MiB` without slots.
  A shorter `--max-context` and `--kv q4_0` make slots cheaper. Recommend only as many slots as the
  user really has active at once (a parent agent plus its sub-agents). After the launch, read the
  engine's own figures in the log: `--batch: N slot sessions on CUDA0 (x GiB each)`,
  `EXL3 expert cache auto: ...` and `EXL3 peer subset: ...`. Run the launch with `--dry-run` first.
- **What to tell the user to expect** (measured on the same hardware; `tok/s` = output tokens per
  second, the streams' rates added):

  | Server | One request alone | 2 at once | 4 at once |
  | --- | ---: | ---: | ---: |
  | 1 GPU, `3.05 bpw`, `--parallel 2 --max-context 125000 --kv q4_0` | 141.9 tok/s | 166.5 tok/s | — |
  | 1 GPU, `3.05 bpw`, `--parallel 4 --max-context 65536 --kv q4_0` | 141.9 tok/s | — | 184.4 tok/s |
  | 1 GPU, `4.5 bpw`, `--parallel 2 --max-context 65536 --kv q8_0` | 118.4 tok/s | 153.5 tok/s | — |
  | 2 GPUs, `4.5 bpw`, `--parallel 4 --max-context 250000 --kv-resident 131072 --kv q8_0` | 120 tok/s | 157 tok/s | 192 tok/s |

  - With four requests at once, each one gets roughly 39 to 55 tok/s. The gain is that nobody waits
    for the others to finish; a single long answer does not get faster.
  - On 2 GPUs the direct GPU-to-GPU link (BAR1 P2P) is used for every window, with `--parallel` as
    without: the layer's data goes to the peer GPU directly instead of through the CPU. Measured with
    one binary and the same prompts, link off against on: one request alone `113-119` against
    `119-121 tok/s` (code-review prompts) and `103-106` against `111-124 tok/s` (essays); four
    requests at once `178-179` against `191-193` and `174-177` against `188-191 tok/s`. Prefill was
    the same within its run-to-run spread (`3,060-3,450 tok/s` either way on a `168K`-token prompt).
    Check the engine log for `P2P active`; `P2P disabled (fallback to host): ...` names the reason,
    and `--peer-p2p off` turns it off.
  - Prompts are read one at a time: each new conversation's first prompt is read on its own (about
    `1.5 s` per `5,000` tokens on this GPU), so sub-agents that start together begin one after
    another. While a long prompt is read, the other slots keep decoding, only slower.
  - A conversation keeps its context only while it has a slot. With more conversations alive than
    slots, the oldest one is dropped and reads its whole history again when it returns. An agent that
    comes back after its sub-agents ran continues from where it left off: measured in an opencode run
    (parent, three sub-agents, then the parent again) the parent's second request read `140` of its
    `7,064` prompt tokens in `255 ms`, against `7,053` tokens in `1,984 ms` before.
  - **Qwen3.8-Flash-Next EXL3 `4.05 bpw` with `--parallel` (measured 2026-12-10, 2× RX 7900 XTX,
    `--kv q8_0`, MTP, automatic `--kv-resident`):**

    | Launch | One request alone | 2 at once | 3 or 4 at once |
    | --- | ---: | ---: | ---: |
    | 2 GPUs, `4.05 bpw`, `--parallel 3 --max-context 250000 --kv q8_0` | 71.9 tok/s | 70.8 tok/s (79.4 decode) | 74.5 tok/s (88.8 decode, 3 slots) |
    | 2 GPUs, `4.05 bpw`, `--parallel 4 --max-context 250000 --kv q8_0` | 69.5 tok/s | 62.1 tok/s (76.5 decode) | 78.2 tok/s (90.6 decode, 4 slots) |
    | 2 GPUs, `4.05 bpw`, `--parallel 4 --max-context 65536 --kv q8_0` | 69+ tok/s | 66.6 tok/s | 83.3 tok/s (95.0 decode, 4 slots) |

- **Customization levers for `--parallel` (Qwen4-35B & Qwen3.8-Flash-Next):**
  - **`--parallel N` (`2..8`, aliases `--slots N` / `--batch N`):** Set to the actual number of
    concurrent conversations or sub-agents needed. Each extra slot takes VRAM (and pinned RAM when
    streaming long-context KV).
  - **`--kv q8_0` (default) | `k8v4` | `q4_0` | `fp16`:** Controls per-slot KV memory (`q8_0` is
    the default Hadamard-rotated 8-bit KV; `k8v4` and `q4_0` save additional VRAM/RAM per slot;
    `fp16` uses 16-bit KV).
  - **`--max-context TOKENS` & `--kv-resident CELLS`:** Leave `--kv-resident` unset for automatic
    VRAM/RAM KV sizing across slots, or pass `--kv-resident 131072` / `65536` / `32768` to force a
    specific VRAM KV window per layer.
  - **`--reserve MIB` & `--peer-reserve MIB`:** Free-VRAM headroom (`512` headless on Qwen4, `640`
    headless on Qwen3.8, `1024` on tight 2-GPU Qwen3.8, `1700` display).
  - **`--no-batch-mtp`:** Per-slot MTP drafting is enabled automatically when MTP is active; pass
    `--no-batch-mtp` to turn per-slot drafting off.
  - **`--prefill TOKENS` & `--prompt-cache N` / `--prompt-cache-every TOKENS`:** Prompt chunk size
    (`8192` default on Qwen; lower on 8–12 GB GPUs) and retained conversation checkpoints for
    multi-turn agent workflows.
- **Not supported together with `--parallel`:** `--peer-prefill-pipe`, `--resident peer`,
  `--draft dflash2`, and models other than the Qwen EXL3 ones. The launcher refuses these combinations
  and names the flag; do not work around it.
  - `--peer-prefill-pipe` is refused for VRAM, not by design: the pipeline keeps its own copy of the
    upper half of the model (dense weights, all `256/256` experts of `L20..39`, a session, a second
    drafter and a prefill workspace) on the peer GPU, about `15 GiB` at a `250K` context - measured
    without `--parallel` it armed next to a `3.09 GiB` decode tier with `4,770 MiB` left on a 24 GB
    peer. With `--parallel` the peer GPU already holds the experts the slot sessions pushed off the
    primary GPU (`10.3 GiB` with four slots), so it does not fit. If the user's work is one very long
    prompt at a time, the pipeline without `--parallel` is the faster choice: `7,130 tok/s` against
    about `3,450 tok/s` on a `168K`-token prompt (same engine, same day).
- **To watch it:** `http://127.0.0.1:8085` in a browser, `GET /slots` (each slot: idle, reading or
  decoding), `GET /metrics` (`live.slots` with each slot's `tok_s`, and `hardware.tok_s` for all of them
  together). The engine prints a `strata batch: ...` line with the window time and MTP acceptance when a
  batch ends.
- **Reference:** [docs/BATCHING.md](BATCHING.md) for how the slots are used, what they cost on other
  hardware, and the limits that apply everywhere.

### 5. One GPU with every expert in VRAM: the decode graph without host hand-over

Nothing to set: this is on by default. Know it when a user asks about decode speed or about an answer
that changed after an update.

- **When it runs:** the expert cache holds every routed expert of every layer in one RDNA3/RDNA4 GPU.
  The engine then plans and runs each decode step's experts on the GPU from one recorded graph instead
  of the host handing over layer after layer; the engine log says `100% VRAM all-resident DualGU graph
  armed`. On a 24 GB card that is the `3.05 bpw` default launch, and the `4.5 bpw` default launch when
  the reserve leaves room for all experts: at a `64K` context the cache got `256/256` experts per layer
  with `--reserve 512` (graph on) and `243/256` with `--reserve 1700` (graph off).
- **When it does not:** with a peer GPU or native CPU expert dispatch, with any experts outside the cache,
  and while a long prompt has borrowed expert cache space (the log says `100% VRAM resident again`
  when it returns). The tested Qwen3.8-Flash-Next EXL3 setup used RAM for overflow experts and did
  not arm the graph.
- **What it gives** (one RX 7900 XTX, default launches, 2026-12-08, this build against the previous
  one): `3.05 bpw` chat decode `123.3 → 134.2 tok/s`, agent sessions `122.7 → 131.5 tok/s`; `4.5 bpw`
  chat decode `123.0 → 135.9 tok/s`, agent sessions `118.7 → 130.9 tok/s`. Prompt speed was the same
  within `0.4 %`.
- **What it changes in answers:** the graph rounds each expert's output to half precision before
  adding, where the other path adds in single precision. A greedy answer (temperature `0`) can
  therefore take another word where two were nearly tied: on 8 fixed prompts, 2 answers differed from
  the previous build, on `3.05 bpw` and on `4.5 bpw` alike (an essay answer and a long code review);
  the other 6, among them the needle and the one-line answers, were the same.
  Greedy text was not repeatable token for token before, either: on `3.05 bpw`, asked three times on
  one server, the previous build answered one of the 8 prompts differently on its second ask and this
  build one on its third.
- **To turn it off:** `STRATA_EXL3_AR_GRAPH=0 ./examples/qwen4-35b-exl3-1gpu.sh ...` gives the
  previous behaviour (with it, the 8 prompts were answered as by the previous build, on both bpw).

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

### Option A2: Building for Qwen3.8-Flash-Next, NemoChonk or MiMo (`build-hip-exl3/strata`)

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

### Calibrating `hipBLASLt` Prefill Tables When Not Present for the User's GPU / ROCm Build

`tools/run_exl3.py` automatically searches `~/.cache/strata/hipblaslt/` first and `tools/hip/` second
for a `<arch>-hipblaslt-<version>.txt` prefill table matching the primary GPU and installed `hipBLASLt`
(`--hipblaslt-tuning auto`, default).

- **When to run calibration:**
  - The PC uses **RDNA4** (`gfx1200` RX 9060 XT, `gfx1201` RX 9070 / 9070 XT / R9700 — existing `gfx120*`
    tables only carry `2560`-dim Qwen3.8 shapes, not `2048`-dim Qwen4 shapes), a smaller **RDNA3** card
    (`gfx1101` RX 7800 XT / 7700 XT, `gfx1102` RX 7600, where CU count differs from 96-CU `gfx1100`),
    **RDNA3.5** (`gfx1151` Strix Halo), or a ROCm / `hipBLASLt` version with no matching file in `tools/hip/`.
  - Or the engine log prints `hipBLASLt solution ... was rejected by this ROCm build` (two ROCm builds
    sharing a version number can index internal kernels differently; the engine falls back safely to its
    built-in WMMA kernels until calibrated).
- **One-command calibration (~20–90 seconds, writes to `~/.cache/strata/hipblaslt/` so `git pull` stays clean):**
  ```sh
  .venv/bin/python tools/tune_hipblaslt.py                 # all presets (Qwen4 + Qwen3.8 + MiMo)
  .venv/bin/python tools/tune_hipblaslt.py --preset qwen4  # faster (~20s): Qwen4-35B shapes only
  .venv/bin/python tools/tune_hipblaslt.py --preset qwen38 # faster (~25s): Qwen3.8 shapes only
  ```
  *(Automatically builds `tune_hipblaslt` in the existing CMake build folder if needed; pass `--gpu N` if
  the primary inference card is not HIP device `0`. Only affects Qwen/MiMo prompt prefill, never decode or
  `strata-hy4`.)*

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

## NemoChonk

Use Steps 1–2 and Step 4 (Python environment and **Option A2**).
Run the commands below from the repository root. Skip Qwen's PLE,
tokenizer conversion, expert packing, vision Python and external drafter
steps. Ask whether the user wants images before downloading a projector.

### Get the text model

The only supported quant is
[kusuriya-labs/NemoChonk-Nano-95B-A7B-Preview-EXL3-INT8](https://huggingface.co/kusuriya-labs/NemoChonk-Nano-95B-A7B-Preview-EXL3-INT8)
at **`--revision 3.25bpw`**. The `main` branch has no weights.
Check the license, available disk (about 40 GiB for text, plus build,
download cache and optional images) and existing downloads first.
Reuse a complete local copy when available.

```sh
.venv/bin/python -m pip install -U huggingface_hub
MODEL="$HOME/models/NemoChonk-Nano-95B-A7B-Preview-EXL3-INT8-3.25bpw"
.venv/bin/hf download kusuriya-labs/NemoChonk-Nano-95B-A7B-Preview-EXL3-INT8 \
  --revision 3.25bpw --local-dir "$MODEL"
(cd "$MODEL" && sha256sum -c SHA256SUMS)
```

Check all six shards, including the two `.int8_w32.safetensors` files,
`model.safetensors.index.json`, `config.json`, `params.json`,
`quantization_config.json` and `tekken.json`. Keep the original filenames.
The loader also accepts `tokenizer/tekken.json`. The bundled MTP weights
are already in the shards.

### Choose the launcher

Use the one-GPU example first unless the user has a working peer pair.
On a 24 GiB RX 7900 XTX with a Ryzen 9 7950X and 96 GiB RAM the single
GPU example planned a 22.11 GiB host arena. Allow additional memory
for the OS, model loading, server, KV and images. Check `free -h` and
the process memory limit. If RAM is tight, start with `--parallel 1`
and try `--prefill 1024` before increasing context.

```sh
LAUNCH=./examples/nemochonk-exl3-1gpu.sh
# For two GPUs, select this instead:
# LAUNCH=./examples/nemochonk-exl3-2gpu-peer.sh
"$LAUNCH" --model-dir "$MODEL" --dry-run
"$LAUNCH" --model-dir "$MODEL"
```

Inspect the JSON for the intended GPU IDs, `arch: mistral5`, model and
`build-hip-exl3/strata`. Pass `--engine-bin /absolute/path/to/strata`
for a custom build. A dry run checks configuration only. Both samples
start one slot with `--max-context 65536 --prefill 4096 --kv q8_0
--draft mtp --spec 2`. The shared launcher alone defaults to prefill 512
and spec 4. For a longer session, append `--max-context 500000
--kv-resident 131072` and verify memory use before adding more slots.

- One GPU: use `--gpu 0` and omit peer flags. Two GPUs: `--peer-device 1`
  indexes the visible pair. Omit `--layer-split`, `--peer-slots` and
  `--peer-prefill-pipe`. Automatic expert parallelism requires a compatible
  RDNA3/3.5/4 pair (`gfx1100`–`gfx1151`, `gfx1200`–`gfx1201`) and bidirectional
  P2P. Omit `--peer-p2p off` on two GPUs.
  The examples reserve 640 MiB on the headless primary and 1700 MiB on
  the display peer. Pass `--reserve 1700` for a display primary. The
  generic launcher defaults to `2048/4096` MiB. Check `M5EP` or
  `M5EP_CACHE` on startup. If peer access fails, use the one-GPU script.
- The optimized NemoChonk path (HIP Graph, native Dense6, wave2 GDP, MoE
  multi-row, kernel fusion, and automatic 2-GPU EP + shared-expert overlap)
  defaults on for all supported RDNA3, RDNA3.5 and RDNA4 WMMA targets. Set
  `STRATA_M5_RDNA_FAST=0` (or `STRATA_EXL3_RDNA_FAST=0`) to opt out if needed.
  The [single-GPU](../mistral_qwen_comparison/22_nemochonk_single_gpu.md) and
  [dual-GPU](../mistral_qwen_comparison/21_nemochonk_two_gpu_defaults.md)
  measurements are from RX 7900 XTX (`gfx1100`) cards only.
- Experimental two-GPU option: `--peer-prefill-borrow on` (native engine:
  `STRATA_M5_EP_BORROW=1`). For chunks above 1024, if static placement
  fails with the full prompt workspace, the engine can temporarily reuse
  expert memory on both cards. Look for `M5EP_BORROW primary=...` and
  check `pinned` (extra host RAM) and `permanent_rows`. Larger windows
  stream those experts and restore them before decode, including when
  decode interrupts prefill. This can add latency. If the plan does not
  fit, the original planner runs. Use `--peer-prefill-borrow off` to
  force the original planner without changing ordinary cache borrowing.
- Keep `--max-context` at least 256. `--prefill auto` selects 512;
  numeric chunks must be `1..8192`. Use `--parallel 1..4` even with
  `--batch-mtp`. Use one slot for `--slot-save-path`.
- `--kv q8_0` (`q8`) enables automatic streaming. `--kv-resident 0`
  disables it; a positive size must be at least 256. With `--kv fp32`
  omit the size or use `0`. FP16, unrotated INT8 and Q4 are unavailable.
- MTP is bundled. `--draft suffix` is also available. Use `--spec 0..7`
  (`0` disables drafts; MTP depth at most 3). Omit `--no-mtp`, DFlash2,
  `--mtp-dir`, `--spec-min-p`, residency, expert placement/repacking,
  control-vector, QSA and PLE flags. `--prompt-cache` and
  `--prompt-cache-every` are supported.
- For one GPU, check `expert cache planned` for the number of covered
  blocks and slots. When experts spill to RAM, compare the default
  `--cpu auto` with `--cpu off` and, for a fixed cap,
  `--cpu on --cpu-threads 14 --cpu-experts 2` on a 16-core host. Reduce
  the workers on smaller CPUs. Check `M5CPU` for the selected ISA and
  `M5EXPERTCACHE` for CPU routes. No CPU work is needed with all experts
  in VRAM. See [the HIP notes](MISTRAL5_HIP.md) for the placement policy.
- Keep checkpoint sampling (`1.0/1.0/0/0.005` for temperature/top-p/top-k/min-p;
  avoid lowering temperature below `1.0`, which increases multi-turn repetition risk)
  and reasoning (`none`, `low`, `high`, `max`; default from Tekken or `high`).
  Keep **`--reasoning-preserve off`** (now the default in the NemoChonk launcher and
  examples): dropping past `[THINK]` blocks from later prompts shortens long contexts
  and prevents multi-turn copy loops on agentic sessions. Pass `--reasoning-preserve on`
  only if a user explicitly wants past thinking kept.
- Check inherited `STRATA_M5_KV_Q8` and `STRATA_M5_MTP` when omitting the
  corresponding flags. CLI values take precedence. The binary alone has
  different defaults; see the [launcher table](../README.md#nemochonk).

### Optional image input

Download only the [ggml-org Q8_0 projector](https://huggingface.co/ggml-org/NemoChonk-Nano-95B-A7B-Preview-GGUF/blob/main/mmproj-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf)
from the GGUF repository (about 1.8 GiB). Keep using the EXL3 text model.
Build the separate `strata-vision` encoder against the llama.cpp source
fetched in Option A2. If `STRATA_GGML_DIR` was set, use that checkout as
`LLAMA_DIR` instead. Stop any previous server on port 8085 first.

```sh
PROJ=mmproj-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf
.venv/bin/hf download ggml-org/NemoChonk-Nano-95B-A7B-Preview-GGUF "$PROJ" --local-dir "$MODEL"
LLAMA_DIR="$PWD/build-hip-exl3/_deps/strata_llamacpp-src"
cmake -S tools/vision -B build-vision -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DLLAMA_DIR="$LLAMA_DIR" -DSTRATA_VISION_HIP=OFF
cmake --build build-vision --target strata-vision -j4
"$LAUNCH" --model-dir "$MODEL" --vision cpu --mmproj "$MODEL/$PROJ" --dry-run
"$LAUNCH" --model-dir "$MODEL" --vision cpu --mmproj "$MODEL/$PROJ"
```

`--vision yes` means CPU for NemoChonk. The CPU build needs no PyTorch.
For GPU encoding, use a separate `build-vision-hip` directory with
`-DSTRATA_VISION_HIP=ON -DCMAKE_PREFIX_PATH=/opt/rocm -DCMAKE_HIP_ARCHITECTURES=gfx1100`
(substitute the actual GPU target), build `strata-vision` there and pass
`--vision-exe "$PWD/build-vision-hip/bin/strata-vision"` with `--vision gpu`
or, on a peer pair, `--vision peer`. Allow extra VRAM on the encoder GPU.
If the encoder fails, check the exact projector path and executable, and
try the CPU build. Omit `--vision-python`.

### Verify and hand over

Keep the server on `127.0.0.1:8085` unless the user requests remote
access and supplies an API key. Verify `/v1/models` and a short chat
request using the curl checks in Step 7. Use the returned model ID.
If images are enabled, attach a known image in the web UI and check
the answer. Report the launcher, GPU assignment, reserves, context
and tested features. See [Mistral5 HIP](MISTRAL5_HIP.md) for diagnostics.

## Step 5: Speculative Decoding Setup (Bundled MTP, Qwen3.8 MTP / DFlash2, or Hy4 DFly2)

- **Qwen4-35B-A3B EXL3:** **Nothing extra to download.** Both tested EXL3 checkpoints bundle
  quantized `mtp.*` weights. On first launch, `run_exl3.py` automatically extracts them into
  `<model>/mtp-rt` (using `tools/exl3/mtp_exl3_to_rt.py`) and enables MTP with **`--spec 3` by
  default** (measured fastest on Qwen4-35B). Users can tune the speculative verify window size
  at any time by passing **`--spec N`** (e.g. `--spec 2` or `--spec 4`). Note that **`--no-mtp` is
  refused in server mode**; choose `--draft mtp` (default), `--draft dflash2`, or `--draft auto-df2`.
- **Tencent Hy4-Flash EXL3:** **Nothing extra to download.** Its EXL3 DFly2 drafter is inside
  the Hy4 model directory and loads automatically alongside default-on `--expert-adapt`.
- **Qwen3.8-Flash-Next EXL3:** Choose **`--draft mtp`** (default, with `--mtp-dir`),
  **`--draft dflash2`** (`--dflash2-dir`), or **`--draft auto-df2`** (`--no-mtp` is refused in server
  mode). Reuse an existing `~/Strata-data/mtp/rt` if present, build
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
  the in-RAM `Avx2Swz2` order (`STRATA_QWEN_AVX2_SWZ2=memory`, automatic: integer-rate experts
  are held permuted in the resident RAM arena itself and read by the `avx2_swz2` kernel with
  `0 MiB` repack cache; half-rate experts stay native; GPU uploads unpermute on the fly) on
  **AVX2 CPUs such as Zen 2/3 (e.g. Ryzen 5800X)** (`isa tier 1`, `HYBRID=2`, `SWIZZLE=0`,
  `0 MiB` repack cache + native AVX2 half-bit support) alongside
  default-on `STRATA_EXL3_SMART_HYBRID=1` (cold/draft misses on CPU + hot misses promoted into the
  adaptive GPU `LRU` cache). Note the measured simulated-AVX2 trade-off (`STRATA_EXL3_CPU_MAX_ISA=avx2`
  on `1× RX 7900 XTX`): `Avx2Swz2` disables direct GPU DMA during prefill (`−22%` on Qwen3.8 1-GPU:
  `1,640` vs `2,101 tok/s`) and on a fast PCIe 4.0 x16 24 GB card pure GPU SDMA (`--cpu off`:
  `47.8 / 43.9 tok/s`) beat AVX2 CPU help (`40.9 / 40.9 tok/s`) on Qwen3.8, while on a tighter 16 GB
  card (`--reserve 8700`) on Qwen4 `3.05 bpw` AVX2 `--cpu on` (`116.1 tok/s` greedy) slightly beat
  `--cpu off` (`114.5 tok/s`). **On any AVX2-only PC, always benchmark `--cpu on` (auto `Avx2Swz2`)
  vs `--cpu off` (pure GPU SDMA) and show the user the prefill/decode compromise before locking in
  the launcher** (see Step 3.3). When all routed experts fit in GPU VRAM, RAM packing and the CPU
  tier are skipped automatically.
- **Qwen3.8-Flash-Next on 2 GPUs:** Start with the defaults in
  `examples/qwen-exl3-2gpu-peer.sh`. With AVX-512BW, one slot, `--resident all`
  and BAR1 P2P, `--cpu auto` enables CPU assistance. With inline GPU hits the CPU
  can compute up to four single-use experts per layer per verification window
  from native weights in RAM. Check `P2P active` at startup and the `cpu` count
  in the decode VRAM hit report. Zero CPU rows are expected when all experts fit in VRAM.
  **If generation stalls, slows down or causes excessive CPU load, retry with
  `--cpu off`** using the same prompt and settings. Leave P2P on. Keep `--cpu off`
  if it resolves the problem. AVX2-only hosts, `--resident peer`, `--resident 0`
  and `--parallel 2` or higher keep GPU-only expert execution by default.
- **Qwen4-35B-A3B on 2 GPUs:** Keep `--cpu off` as in `examples/qwen4-35b-exl3-2gpu-peer.sh`.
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

# Several requests at once (a coding agent with sub-agents, several chats): --parallel 2..8 on either launcher.
# Each configuration below was measured; read Step 3.4 for what a slot costs and what the user should expect.
./examples/qwen4-35b-exl3-1gpu.sh --model-dir /path/to/Qwen4-35B-A3B-EXL3-3.05bpw --parallel 2 --max-context 125000 --kv q4_0
./examples/qwen4-35b-exl3-1gpu.sh --model-dir /path/to/Qwen4-35B-A3B-EXL3-4.5bpw --parallel 2 --max-context 65536 --kv q8_0
./examples/qwen4-35b-exl3-2gpu-peer.sh --model-dir /path/to/Qwen4-35B-A3B-EXL3-4.5bpw --parallel 4 --max-context 250000 --kv-resident 131072 --kv q8_0

# 2 GPUs (fastest PCIe x16 slot first; automatic placement and BAR1 P2P):
./examples/qwen4-35b-exl3-2gpu-peer.sh --model-dir /path/to/Qwen4-35B-A3B-EXL3-4.5bpw --max-context 65536 --prefill 8192 --peer-balance auto
# Request 128 experts per layer on each GPU:
./examples/qwen4-35b-exl3-2gpu-peer.sh --model-dir /path/to/Qwen4-35B-A3B-EXL3-4.5bpw --max-context 65536 --prefill 8192 --peer-balance 50

# Highly experimental (--experts 16, range 1..32, default 8): routes 16 experts per token/layer to explore
# higher quality at the expense of speed (~2× routed-expert work per token). Do NOT enable unless the user asks.
# Pair with --token-alpha (alias --moe-token-alpha, or STRATA_MOE_TOKEN_ALPHA=1) to normalize all N routed
# expert weights by the model's training-time top-k_train probability mass (k_train=8 on Qwen4-35B, Eq. 4
# "Token Alpha" from Ebing & Glavaš, Watch Your Norms, arXiv:2612.13386) instead of diluting the top-8 weights
# by renormalizing all 16 to sum to 1 (fused into the 1-warp router kernel in prefill and decode, zero latency overhead).
# Measured on RX 7900 XTX (2026-12-11): 82.4 tok/s on 1 GPU (3.05 bpw), 86.2 tok/s on 1 GPU (4.5 bpw),
# and 67.7 tok/s solo / 131.5 tok/s aggregate across 4 slots on 2 GPUs (4.5 bpw, --parallel 4).
./examples/qwen4-35b-exl3-1gpu.sh --model-dir /path/to/Qwen4-35B-A3B-EXL3 --experts 16 --token-alpha
./examples/qwen4-35b-exl3-2gpu-peer.sh --model-dir /path/to/Qwen4-35B-A3B-EXL3 --experts 16 --token-alpha

# Optional experimental 2-GPU chunk pipeline prefill (bump --reserve 1024 to avoid low-VRAM paging warnings):
./examples/qwen4-35b-exl3-2gpu-peer.sh --model-dir /path/to/Qwen4-35B-A3B-EXL3 --peer-prefill-pipe --reserve 1024
```

### Qwen3.8-Flash-Next EXL3

```sh
./examples/qwen-exl3-1gpu.sh --model-dir /path/to/qwen-exl3 --mtp-dir /path/to/mtp/rt
./examples/qwen-exl3-2gpu-peer.sh --model-dir /path/to/qwen-exl3 --mtp-dir /path/to/mtp/rt
./examples/qwen-exl3-2gpu-peer.sh --model-dir /path/to/qwen-exl3 --mtp-dir /path/to/mtp/rt --parallel 4 --max-context 250000
```

### Images with Qwen4 and Qwen3.8 EXL3

**Vision is optional and off by default.** If the user hasn't said whether they
need image input, ask whether to enable it. For text-only serving, omit `--vision`
and skip the vision Python setup.

To enable images, add `--vision cpu` to encode in RAM, `--vision gpu` to use the
main GPU, or `--vision peer` to use the GPU selected by `--peer-device`. As with
Strata setup, `--vision yes` means `gpu`. `--vision-tokens N` caps each image at
`N` tokens (default 1,024). Image requests use the same chat API.

The encoder reads the model's own safetensors: Qwen4 bundles them in the text model's
shards; Qwen3.8 can bundle them in its shards or ship a `vision_k6.safetensors` sidecar.
On the GPU, EXL3 matrices stay packed and are decoded in sections during image
encoding. Dense BF16 vision weights stay BF16. On the CPU, the encoder loads the
weights as FP32. The launch log shows the format, device, and weight size.
No converted model file is needed.

#### Set up the vision Python

The encoder needs PyTorch, NumPy and Pillow. The standard Strata `.venv` does not
install PyTorch. `--vision-python /path/to/bin/python` selects the interpreter
for the image encoder only. Omit it if the Python running Strata already passes
the checks for the chosen vision mode.

1. **Look for an existing environment first.** Try Strata's interpreter and any
   existing PyTorch environments, such as a ROCm venv used by another local model
   runner. Use the environment's `bin/python` path, not its resolved symlink.
   For CPU vision, check imports and a CPU tensor operation:

   ```bash
   VISION_PYTHON=.venv/bin/python  # or /path/to/another/venv/bin/python
   "$VISION_PYTHON" -c 'import torch, numpy, PIL; print(torch.ones(1).item())'
   ```

   For GPU or peer vision, verify that PyTorch is built for ROCm and can run a
   small matrix multiply on the actual card. Replace `1` with the physical HIP
   index of the card that will run vision (the first `--gpu` entry for `gpu`, or
   the entry selected by `--peer-device` for `peer`):

   ```bash
   HIP_VISIBLE_DEVICES=1 "$VISION_PYTHON" - <<'PY'
   import numpy, PIL, torch
   assert torch.version.hip and torch.cuda.is_available(), "ROCm GPU not available"
   x = torch.ones((16, 16), device="cuda:0", dtype=torch.float16)
   print(torch.version.hip, torch.cuda.get_device_name(0), (x @ x)[0, 0].item())
   PY
   ```

2. **If no suitable environment exists, set one up for the user.** Create a
   separate venv under the user's home directory, keeping the server's `.venv`
   for Strata. Use a Python version supported by the wheel.

   ```bash
   python3 -m venv "$HOME/.venvs/strata-vision"
   VISION_PYTHON="$HOME/.venvs/strata-vision/bin/python"
   ```

   For CPU vision, install the CPU wheel:

   ```bash
   "$VISION_PYTHON" -m pip install --index-url https://download.pytorch.org/whl/cpu torch
   ```

   For GPU or peer vision, use the wheel command from
   [AMD's PyTorch on ROCm guide](https://rocm.docs.amd.com/projects/ai-ecosystem/en/latest/frameworks/pytorch/install.html)
   or the [PyTorch installer](https://pytorch.org/get-started/locally/) (Linux, pip,
   ROCm). Match the GPU's `gfx` target, Python version and ROCm stack. Run the
   selected command with `"$VISION_PYTHON" -m pip`; the encoder only needs
   `torch` from the PyTorch packages. A CPU or NVIDIA CUDA wheel cannot run this
   GPU path.

   ```bash
   "$VISION_PYTHON" -m pip install numpy Pillow
   ```

3. **Verify and launch.** Run the appropriate check again, then pass
   `--vision-python "$VISION_PYTHON"` to the launcher. Check the launch log for the
   expected device and make one image request. This setup uses the model's existing
   vision weights.

For `--vision gpu` and `--vision peer`, Strata starts the encoder and warms it up
at the full image-token cap before the text engine measures free VRAM on the
selected card. The launch log reports the encoder's memory use and the free VRAM
before text engine sizing. **Do not add projector memory to `--reserve` or
`--peer-reserve`.** Those flags still request free headroom; any display VRAM
already in use is separate.

On an RX 7900 XTX with a Ryzen 9 7950X, keeping the tower packed reduces
PyTorch's VRAM reserve after a 1,024-token warm-up. The packed column was
measured on 2026-12-09 with the HIP decode kernels described below and is the
median of five uncached encodes of one 384 × 224 image (84 tokens). The unpacked
column is from 2026-12-08 and the median of three. Both exclude text generation.

| Vision tower | Weights: unpacked FP16 → packed | PyTorch reserve: unpacked → packed | Encode time: unpacked → packed |
|---|---:|---:|---:|
| Qwen4 35B, 4.5 bpw text | 852 → 434 MiB | 1,234 → 856 MiB | 12 → 16 ms |
| Qwen3.8 NEXT, 4.05 bpw text | 856 → 330 MiB | 1,240 → 714 MiB | 12 → 16 ms |

On a HIP GPU the packed decoder is a small kernel library (`tools/exl3/vision_hip.hip`).
The encoder compiles it on first start with ROCm's `amdclang++` (about 1 s on
the XTX) into `~/.cache/strata/vision_hip_<arch>_<hash>.so` and reuses it after.
It decodes each strip of a layer's weights from the trellis with no lookup
table and fuses the two Hadamard transforms around the matrix multiply, so the
int16 trellis stays the only copy of the weights. Without a compiler, or with
`STRATA_VISION_HIP=0`, the encoder uses the previous PyTorch decoder as a
fallback. The same machine, 2026-12-09:

| Vision tower | 84-token encode: PyTorch → HIP | 1,024-token encode: PyTorch → HIP | Reserve after warm-up: PyTorch → HIP | Peak reserve: PyTorch → HIP |
|---|---:|---:|---:|---:|
| Qwen4 35B, 4.5 bpw text | 123 → 16 ms | 369 → 136 ms | 970 → 856 MiB | 994 → 848 MiB |
| Qwen3.8 NEXT, 4.05 bpw text | 124 → 16 ms | 370 → 137 ms | 882 → 714 MiB | 898 → 746 MiB |

The "PyTorch" columns are the decoder before the kernels (a 64K lookup table,
512-column strips). The embeddings of the two decoders differ by fp16 rounding
only: cosine similarity above 0.99998 and relative L2 below 0.5 % on both
towers at 84 and 1,024 tokens. The fallback without a compiler is that older
decoder (119 ms for 84 tokens, the same 970 and 882 MiB, bit-identical
embeddings). At 84 tokens the encoder is now limited by issuing about 500
small GPU operations from Python, at 1,024 tokens by attention and the matrix
multiplies.

```bash
.venv/bin/python tools/run_exl3.py --model-dir /path/to/qwen4-exl3 \
  --gpu 0,1 --peer-device 1 --reserve 512 --peer-reserve 1700 --parallel 4 --vision peer \
  --vision-python /path/to/rocm-venv/bin/python
```

With `--parallel`, an image request takes a free slot (`BGENI`) and is read and
decoded beside the text requests in the other slots: each slot has its own
image-position table (about `0.75 MiB` per slot at `64K` context, `12 MiB` at
`1M`), so a picture no longer waits for the slots to empty, and the text does
not wait for it. Measured on RX 7900 XTX ×2, Qwen4-35B-A3B EXL3 (`qwen4-35B-exl3-4bpw`),
`--parallel 4 --vision peer --max-context 65536`, model `qwen4-35B-exl3-4bpw`, 2026-12-09: two stories
decoding in slots 0 and 1 (about `72-77 tok/s` each), a red circle and a blue
square sent while they ran; each was admitted about `0.7 s` after it was sent
(`242` prompt tokens, `325 ms`) and answered `circle red` and `It's a blue
square`, and the stories went on to their `1,166` and `1,223` tokens. The next
turn of the picture's conversation (the picture sent again) reused `237` of its
`264` tokens from its slot and answered `red`. Not measured: a picture in a slot
on a layer split with more than two GPUs, or pictures in two slots with `64K`
context. `STRATA_PARALLEL_VISION=0` brings back the old way (the picture waits
for the slots). `--peer-prefill-pipe` and `--draft dflash2` remain incompatible
with vision. Ordinary peer expert offload and BAR1 transfers still work with
`--vision peer`.

#### GPU vision uses a CPU core while idle

If the `tools/exl3/vision.py` process stays near 100% CPU with no requests
running, its ROCm runtime may be spinning while waiting for GPU events. On an
RX 7900 XTX (2026-12-08), we traced this to `AsyncEventsLoop` in the HSA library
from the ROCm 7.14.1 wheel used by PyTorch `2.14.1+rocm7.14`. A tiny PyTorch
matrix multiply reproduced it without Strata. The text engine used a different
build of the HSA library from the system ROCm installation.

On that machine, preloading the HSA library from system ROCm 7.14.0 pre3 dropped
the idle vision process from about 100% to 0–1% CPU and produced identical
embeddings for the same test image. This workaround is only for a matching
system ROCm stack. Leave it out if the encoder already idles normally.

To try it for the encoder alone, save this as `vision-python-system-rocm.sh`,
using the paths for your ROCm library and PyTorch environment:

```sh
#!/bin/sh
export LD_PRELOAD="/opt/rocm/lib/libhsa-runtime64.so.1${LD_PRELOAD:+:$LD_PRELOAD}"
exec /path/to/rocm-venv/bin/python "$@"
```

Run `chmod +x vision-python-system-rocm.sh` and restart Strata with
`--vision-python ./vision-python-system-rocm.sh`. Check that an image request
works and the encoder returns to low CPU use when idle.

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
- The model ID to enter in the client: the server advertises `qwen3.8-flash-next` for the Qwen EXL3
  models unless the launch was given `--model-name <id>`; it also serves requests that name any other model.
- If the user asked for `--parallel N`: how many slots the engine carved (from its log), and that
  `GET /slots` shows each one (Step 3.4).
- Exact start command, log file path, and how to stop the server cleanly.
