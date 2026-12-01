# Portable EXL3 sample launchers

Sample launchers for **Qwen3.8-Flash-Next EXL3** (`3.05` and `4.05 bpw`) and
**Tencent Hy4-Flash EXL3** (`3.08 bpw`) on 1 or 2 AMD RDNA3 / RDNA4 GPUs.
None of these scripts hardcode machine-specific paths, PCI bus IDs, or GPU slot
counts, and none of them paste long `STRATA_*` / `HY4_*` environment recipes:
the C++ engines select the RDNA3/RDNA4 fast kernel, prefill, in-RAM Band-8, and
online adaptation defaults automatically at startup.

| Script | Model family | GPUs | Default behavior |
| --- | --- | --- | --- |
| `qwen-exl3-1gpu.sh` | Qwen3.8-Flash-Next EXL3 | 1 GPU | Auto VRAM cache (`512 MiB` headless reserve), fast 16-thread in-RAM Band-8 expert pool (`--repack-in-memory`, automatic on AVX-512BW + RDNA3/RDNA4), bounded CPU singleton-miss help (`STRATA_EXL3_CPU_HYBRID=3`). Accepts `--mtp-dir` or `--draft dflash2 --dflash2-dir`. |
| `qwen-exl3-2gpu-peer.sh` | Qwen3.8-Flash-Next EXL3 | 2 GPUs | Primary GPU 0 + peer expert offload on GPU 1, automatic VRAM sizing (`512 MiB` headless primary / `1700 MiB` display-peer reserves), automatic PCIe BAR1 P2P decode probe (`--peer-p2p auto`). |
| `qwen-exl3-3bpw-resident-all.sh` | Qwen3.8-Flash-Next EXL3 | 2 GPUs | 250K-context 3.05 bpw preset (`--resident all`, automatic primary & peer sizing, auto BAR1 P2P). |
| `qwen-exl3-4bpw-resident-peer.sh` | Qwen3.8-Flash-Next EXL3 | 2 GPUs | Lower-RAM 4.05 bpw preset (`--resident peer`: peer-owned experts live only in peer VRAM, auto BAR1 P2P). |
| `hy4-exl3-1gpu.sh` | Tencent Hy4-Flash EXL3 | 1 GPU | GPU-resident 42-layer forward + profile-seeded VRAM cache with default-on `--expert-adapt` + 52 GiB in-RAM Band-8 `--expert-arena` + CPU Band-8 cold-miss overlap + bundled GPU DFly2 drafter (`block=3`). Pass `--kv q8_0` for Hadamard-rotated INT8 KV. |
| `hy4-exl3-2gpu-peer.sh` | Tencent Hy4-Flash EXL3 | 2 GPUs | Primary GPU 0 + peer GPU 1 profile-seeded caches (`auto`, `512 MiB` / `1700 MiB` reserves) with default-on `--peer-p2p auto`, `--expert-adapt`, 52 GiB Band-8 RAM arena, async WMMA prefill stager, and bundled GPU DFly2 drafter (`auto 2..6`). Pass `--kv q8_0` for Hadamard-rotated INT8 KV. |

## Quick start

```sh
# Qwen 3.05 or 4.05 bpw — 1 GPU (fast in-RAM Band-8 + CPU help enabled automatically; no disk pack needed)
./examples/qwen-exl3-1gpu.sh --model-dir /path/to/qwen-exl3 --mtp-dir /path/to/mtp/rt
./examples/qwen-exl3-1gpu.sh --model-dir /path/to/qwen-exl3 --draft dflash2 --dflash2-dir /path/to/dflash2-exl3

# Qwen 3.05 or 4.05 bpw — 2 GPUs (fastest PCIe slot as GPU 0, slower slot as peer GPU 1)
./examples/qwen-exl3-2gpu-peer.sh --model-dir /path/to/qwen-exl3 --mtp-dir /path/to/mtp/rt

# Hy4-Flash EXL3 — 1 GPU or 2 GPUs (DFly2 drafter & tokenizer are inside the model directory)
./examples/hy4-exl3-1gpu.sh --model-dir /path/to/hy4-flash-exl3
./examples/hy4-exl3-2gpu-peer.sh --model-dir /path/to/hy4-flash-exl3
```

Append `--dry-run` to any launcher to inspect the resolved engine command and
environment JSON without starting the server or loading weights.

## PCIe slots, VRAM reserves, smaller cards (8–16 GB), and lower-RAM opt-outs

- **PCIe slot ordering (2 GPUs):** Put the card on the **fastest PCIe link** (e.g. CPU `x16`)
  first in `--gpu`, and the slower slot (e.g. chipset `x4`) as the peer GPU.
- **VRAM reserves:** Use **`--reserve 512`** (`--peer-reserve 512`) for a headless GPU,
  and **`--reserve 1700`** (`--peer-reserve 1700`) if the GPU drives a monitor.
- **8–12 GB GPUs (e.g. RX 7600, RX 7700 XT, RX 9060 XT):**
  - Qwen: `--max-context 16384 --prefill 2048 --reserve 512` (or `1700` if driving a screen)
  - Hy4: `--max-context 16384 --prefill-batch 1024` (if 0 expert slots fit in VRAM,
    `strata-hy4` keeps dense/MLA/DFly2 on GPU and runs routed experts on CPU).
- **System RAM opt-outs (you decide — nothing is silently downgraded):**
  - Qwen on 2 GPUs: `qwen-exl3-4bpw-resident-peer.sh` (`--resident peer`, ~`37–40 GiB` pinned RAM at 4bpw).
  - Qwen (1 or 2 GPUs): `--resident 0` keeps routed experts file-backed on SSD (~`2–4 GiB` RAM).
  - Hy4 (1 or 2 GPUs): `--no-expert-arena` keeps routed experts file-backed on SSD instead of
    staging the ~`52.3 GiB` RAM arena (`--expert-arena` is enabled by default so slim 64 GB OS
    setups can keep the full arena in RAM if desired).
