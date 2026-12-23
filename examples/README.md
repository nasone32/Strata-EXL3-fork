# Portable EXL3 sample launchers

Sample launchers for **Qwen4-35B-A3B EXL3** (`3.05` and `4.5 bpw`), **Qwen3.8-Flash-Next EXL3**
(`3.05` and `4.05 bpw`), **NemoChonk Nano EXL3** ([Turboderp 3.12 bpw](https://huggingface.co/turboderp/NemoChonk-Nano-95B-A7B-Preview-exl3/tree/sc_3.12bpw)) and **Tencent Hy4-Flash EXL3** (`3.08` and `3.56 bpw`) on 1 or 2 AMD
RDNA3 / RDNA4 GPUs. None of these scripts hardcode machine-specific paths, PCI bus IDs, or GPU slot
counts, and none of them paste long `STRATA_*` / `HY4_*` environment recipes: the C++ engines select
the RDNA3/RDNA4 fast kernel, prefill, automatic 100%-VRAM sizing, in-RAM Band-8 / `Avx2Swz2`, BAR1
P2P, RAM KV streaming, and online adaptation defaults automatically at startup.

| Script | Model family | GPUs | Default behavior |
| --- | --- | --- | --- |
| `nemochonk-exl3-1gpu.sh` | NemoChonk Nano 95B-A7B Preview | 1 GPU | GPU 0, 640 MiB reserve, RAM staging. |
| `nemochonk-exl3-2gpu-peer.sh` | NemoChonk Nano 95B-A7B Preview | 2 GPUs | GPU 0 + peer 1, 640/1700 MiB reserves, bidirectional P2P required. |
| `qwen4-35b-exl3-1gpu.sh` | Qwen4-35B-A3B EXL3 | 1 GPU | Keeps 100% of experts in VRAM (`0 GiB` RAM arena) automatically when they fit within `--reserve` (e.g. `3.05 bpw` on 24 GB), or offloads overflow experts to fast Band-8/`Avx2Swz2` RAM with CPU help. Auto-extracts bundled EXL3 MTP (`--spec 3` default; pass `--spec N` to tune), streams `ngram_embedding.safetensors` from SSD (`--ple-io direct`), and auto-enables RAM KV streaming (`--kv-resident 131072`) if `--max-context` exceeds VRAM. |
| `qwen4-35b-exl3-2gpu-peer.sh` | Qwen4-35B-A3B EXL3 | 2 GPUs | Primary GPU 0 (`x16`) + overflow-only peer GPU 1 (`x4`) with automatic BAR1 P2P (`--peer-p2p auto`) and `0 GiB` expert RAM when primary + peer VRAM fit all experts. Auto-extracts bundled MTP (`--spec 3`). Append `--peer-prefill-pipe --reserve 1024` to enable experimental 2-GPU chunk pipeline prefill without low-VRAM paging warnings. |
| `qwen-exl3-1gpu.sh` | Qwen3.8-Flash-Next EXL3 | 1 GPU | Auto VRAM cache (`640 MiB` headless reserve), fast 16-thread in-RAM Band-8 expert pool (`--repack-in-memory`, automatic on AVX-512BW + RDNA3/RDNA4), bounded CPU singleton-miss help (`STRATA_EXL3_CPU_HYBRID=3`). Accepts `--draft mtp --mtp-dir` (default), `--draft dflash2 --dflash2-dir`, or `--draft auto-df2` (`--no-mtp` is refused in server mode). |
| `qwen-exl3-2gpu-peer.sh` | Qwen3.8-Flash-Next EXL3 | 2 GPUs | Primary GPU 0 + peer expert offload on GPU 1, automatic VRAM sizing (`640 MiB` headless primary — bump to `1024 MiB` under tight 2-GPU VRAM — and `1700 MiB` display-peer reserves), automatic PCIe BAR1 P2P decode probe (`--peer-p2p auto`). |
| `qwen-exl3-3bpw-resident-all.sh` | Qwen3.8-Flash-Next EXL3 | 2 GPUs | 250K-context 3.05 bpw preset (`--resident all`, automatic primary & peer sizing, auto BAR1 P2P). |
| `qwen-exl3-4bpw-resident-peer.sh` | Qwen3.8-Flash-Next EXL3 | 2 GPUs | Lower-RAM 4.05 bpw preset (`--resident peer`: peer-owned experts live only in peer VRAM, auto BAR1 P2P). |
| `hy4-exl3-1gpu.sh` | Tencent Hy4-Flash EXL3 | 1 GPU | GPU-resident 42-layer forward + profile-seeded VRAM cache with default-on `--expert-adapt` + 52 GiB in-RAM Band-8 `--expert-arena` + CPU Band-8 cold-miss overlap + bundled GPU DFly2 drafter (`block=3`). Pass `--kv q8_0` for Hadamard-rotated INT8 KV. |
| `hy4-exl3-2gpu-peer.sh` | Tencent Hy4-Flash EXL3 | 2 GPUs | Primary GPU 0 + peer GPU 1 profile-seeded caches (`auto`, `512 MiB` / `1700 MiB` reserves) with default-on `--peer-p2p auto`, `--expert-adapt`, 52 GiB Band-8 RAM arena, async WMMA prefill stager, and bundled GPU DFly2 drafter (`auto 2..6`). Pass `--kv q8_0` for Hadamard-rotated INT8 KV. |

## Quick start

For NemoChonk, follow the [download and build instructions](../README.md#nemochonk).
Both examples use bundled MTP (`--spec 2`), Q8 KV, 65536 context and
`--prefill 4096`. Reasoning preservation defaults to `on`; pass `--reasoning-preserve off` to omit earlier thinking. For images, build `strata-vision` and append
`--vision cpu --mmproj "$MODEL/mmproj-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf"`.

```sh
# NemoChonk Nano (Linux HIP, auto-detects 3.12 and legacy 3.25 bpw)
./examples/nemochonk-exl3-1gpu.sh --model-dir "$MODEL"
./examples/nemochonk-exl3-2gpu-peer.sh --model-dir "$MODEL"

# Qwen4-35B-A3B EXL3 (3.05 or 4.5 bpw) — 1 GPU or 2 GPUs (MTP & tokenizer auto-built from model dir on first start)
./examples/qwen4-35b-exl3-1gpu.sh --model-dir /path/to/Qwen4-35B-A3B-EXL3-3.05bpw
./examples/qwen4-35b-exl3-2gpu-peer.sh --model-dir /path/to/Qwen4-35B-A3B-EXL3-4.5bpw
./examples/qwen4-35b-exl3-2gpu-peer.sh --model-dir /path/to/Qwen4-35B-A3B-EXL3-4.5bpw --peer-prefill-pipe --reserve 1024   # experimental 2-GPU prefill

# Qwen4-35B-A3B EXL3 at 1M context (auto-streams KV from RAM with 128K in VRAM; pass --kv-resident 65536 on low-VRAM GPUs)
./examples/qwen4-35b-exl3-1gpu.sh --model-dir /path/to/Qwen4-35B-A3B-EXL3-4.5bpw --max-context 1048576 --kv fp16

# Qwen3.8-Flash-Next EXL3 — 1 GPU or 2 GPUs
./examples/qwen-exl3-1gpu.sh --model-dir /path/to/qwen-exl3 --mtp-dir /path/to/mtp/rt
./examples/qwen-exl3-1gpu.sh --model-dir /path/to/qwen-exl3 --draft dflash2 --dflash2-dir /path/to/dflash2-exl3
./examples/qwen-exl3-2gpu-peer.sh --model-dir /path/to/qwen-exl3 --mtp-dir /path/to/mtp/rt

# Hy4-Flash EXL3 — 1 GPU or 2 GPUs (DFly2 drafter & tokenizer are inside the model directory)
./examples/hy4-exl3-1gpu.sh --model-dir /path/to/hy4-flash-exl3 --kv q8_0
./examples/hy4-exl3-2gpu-peer.sh --model-dir /path/to/hy4-flash-exl3 --kv q8_0
```

Append `--dry-run` to any launcher to inspect the resolved engine command and
environment JSON without starting the server or loading weights.

## PCIe slots, VRAM reserves, long-context KV streaming, and lower-RAM opt-outs

- **PCIe slot ordering (2 GPUs):** Put the card on the **fastest PCIe link** (e.g. CPU `x16`)
  first in `--gpu`, and the slower slot (e.g. chipset `x4`) as the peer GPU.
- **VRAM reserves:** Use **`--reserve 512`** (`--peer-reserve 512`) for a headless GPU on
  **Qwen4-35B** and **Hy4-Flash**, and **`--reserve 640`** for a headless GPU on
  **Qwen3.8-Flash-Next** (on `2× RX 7900 XTX` Qwen3.8 `4.05 bpw`, `--reserve 512` left only `131 MiB`
  free on GPU 0 during an 8k prompt and triggered `#2065` driver-paging warnings; `--reserve 640`
  clears the warning on 1 GPU with no speed loss). On tight 2-GPU Qwen3.8 or with
  `--peer-prefill-pipe` on Qwen4, bump `--reserve` to **`1024`**. Use **`--reserve 1700`**
  (`--peer-reserve 1700`) if the GPU drives a monitor.
- **Long-context KV offload (`--kv-resident`):** If `--max-context` does not fit in VRAM, Qwen
  automatically mirrors KV in pinned RAM with **`131072` (`128K`)** resident cells/layer in VRAM.
  On **8–16 GB / low-VRAM GPUs**, pass **`--kv-resident 65536`** (`64K` resident in VRAM).
- **8–12 GB GPUs (e.g. RX 7600, RX 7700 XT, RX 9060 XT):**
  - Qwen4-35B: `--max-context 16384 --prefill 2048 --reserve 512` (or `1700` if driving a screen)
  - Qwen3.8: `--max-context 16384 --prefill 2048 --reserve 640` (or `1700` if driving a screen)
  - Hy4: `--max-context 16384 --prefill-batch 1024` (if 0 expert slots fit in VRAM,
    `strata-hy4` keeps dense/MLA/DFly2 on GPU and runs routed experts on CPU).
- **System RAM opt-outs (you decide — nothing is silently downgraded):**
  - Qwen4-35B: automatically uses `0 GiB` expert RAM whenever 100% of routed experts fit in GPU VRAM.
  - Qwen on 2 GPUs: `qwen-exl3-4bpw-resident-peer.sh` (`--resident peer`, ~`37–40 GiB` pinned RAM at Qwen3.8 4bpw).
  - Qwen (1 or 2 GPUs): `--resident 0` keeps routed experts file-backed on SSD (~`2–4 GiB` RAM).
  - Hy4 (1 or 2 GPUs): `--no-expert-arena` keeps routed experts file-backed on SSD instead of
    staging the ~`52.3 GiB` RAM arena.
