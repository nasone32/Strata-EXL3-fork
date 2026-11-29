# Portable EXL3 sample launchers

Sample launchers for **Qwen3.8-Flash-Next EXL3** (`3.05` and `4.05 bpw`) and
**Tencent Hy4-Flash EXL3** (`3.08 bpw`) on 1 or 2 AMD RDNA3 / RDNA4 GPUs.
None of these scripts hardcode machine-specific paths, PCI bus IDs, or GPU slot
counts, and none of them paste long `STRATA_*` / `HY4_*` environment recipes:
the C++ engines select the RDNA3/RDNA4 fast kernel and prefill defaults
automatically at startup.

| Script | Model family | GPUs | Default behavior |
| --- | --- | --- | --- |
| `qwen-exl3-1gpu.sh` | Qwen3.8-Flash-Next EXL3 | 1 GPU | Auto VRAM cache, pinned RAM expert pool, bounded CPU singleton-miss help (`STRATA_EXL3_CPU_HYBRID=3`). Accepts `--mtp-dir`, `--draft dflash2 --dflash2-dir`, or `--experts <pack.strata-experts.json>`. |
| `qwen-exl3-2gpu-peer.sh` | Qwen3.8-Flash-Next EXL3 | 2 GPUs | Primary GPU 0 + peer expert offload on GPU 1, automatic VRAM sizing (`768 MiB` primary / `2048 MiB` display-peer reserves), host collection (P2P off). |
| `qwen-exl3-3bpw-resident-all.sh` | Qwen3.8-Flash-Next EXL3 | 2 GPUs | 250K-context 3.05 bpw preset (`--resident all`, automatic primary & peer sizing). |
| `qwen-exl3-4bpw-resident-peer.sh` | Qwen3.8-Flash-Next EXL3 | 2 GPUs | Lower-RAM 4.05 bpw preset (`--resident peer`: peer-owned experts live only in peer VRAM). |
| `hy4-exl3-1gpu.sh` | Tencent Hy4-Flash EXL3 | 1 GPU | GPU-resident 42-layer forward + auto VRAM expert cache + 52 GiB Band-8 RAM arena (when >=60 GiB RAM is free) + CPU Band-8 cold-miss overlap + bundled GPU DFly2 drafter (`block=3`). |
| `hy4-exl3-2gpu-peer.sh` | Tencent Hy4-Flash EXL3 | 2 GPUs | Primary GPU 0 + peer GPU 1 hot expert caches (`auto`), 52 GiB Band-8 RAM arena, async WMMA prefill stager, and bundled GPU DFly2 drafter (`auto 2..6`). |

## Quick start

```sh
# Qwen 3.05 or 4.05 bpw — 1 GPU (with MTP or compressed EXL3 DFlash2)
./examples/qwen-exl3-1gpu.sh --model-dir /path/to/qwen-exl3 --mtp-dir /path/to/mtp/rt
./examples/qwen-exl3-1gpu.sh --model-dir /path/to/qwen-exl3 --draft dflash2 --dflash2-dir /path/to/dflash2-exl3

# Qwen 3.05 or 4.05 bpw — 1 GPU with offline Band-8 packed experts
./examples/qwen-exl3-1gpu.sh --model-dir /path/to/qwen-4bpw \
  --experts /path/to/qwen-4bpw.strata-experts.json --mtp-dir /path/to/mtp/rt

# Qwen 3.05 or 4.05 bpw — 2 GPUs
./examples/qwen-exl3-2gpu-peer.sh --model-dir /path/to/qwen-exl3 --mtp-dir /path/to/mtp/rt

# Hy4-Flash EXL3 — 1 GPU or 2 GPUs (DFly2 drafter & tokenizer are inside the model directory)
./examples/hy4-exl3-1gpu.sh --model-dir /path/to/hy4-flash-exl3
./examples/hy4-exl3-2gpu-peer.sh --model-dir /path/to/hy4-flash-exl3
```

Append `--dry-run` to any launcher to inspect the resolved engine command and
environment JSON without starting the server or loading weights.

## Smaller cards (8–16 GB VRAM) and display reserves

- Raise `--reserve 2048` if your **single** or **primary** GPU drives a desktop
  monitor (`--peer-reserve 768` if the second GPU is headless).
- On **8–12 GB** RDNA3/RDNA4 cards (for example RX 7600, RX 7700 XT, RX 9060 XT),
  lower context and prompt chunk sizes if VRAM is tight:
  - Qwen: `--max-context 16384 --prefill 2048 --reserve 1024`
  - Hy4: `--max-context 16384 --prefill-batch 1024` (if 0 expert slots fit in
    VRAM above the reserve, `strata-hy4` keeps dense/MLA/DFly2 on the GPU and
    runs routed experts on the CPU tier).
- On machines with **under 64 GB of system RAM**:
  - Qwen on 2 GPUs: use `qwen-exl3-4bpw-resident-peer.sh` (`--resident peer`).
  - Qwen native (unrepacked): pass `--resident 0` for file-backed expert staging.
  - Hy4: `serve_hy4.py` automatically skips `--expert-arena` when under 60 GiB of
    RAM is available (or pass `--no-expert-arena` explicitly).
