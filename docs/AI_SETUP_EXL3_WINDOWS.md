# EXL3 Setup Guide for AI Coding Agents (native Windows, AMD HIP — RDNA3 & RDNA4)

Use this guide when setting up **[nasone32/Strata-EXL3-fork](https://github.com/nasone32/Strata-EXL3-fork)**
for a user on Windows with AMD Radeon cards. For Linux, use
[AI_SETUP_EXL3_AMD.md](AI_SETUP_EXL3_AMD.md). The inherited GGUF installer, its
batch files and its release ZIP do not install this fork's EXL3 engines.

## Supported models

| Model | EXL3 checkpoints | Notes |
| --- | --- | --- |
| **Qwen4-35B-A3B** | [`3.05 bpw`](https://huggingface.co/ProCreations/Qwen4-35B-A3B-EXL3-3.05bpw), [`4.5 bpw`](https://huggingface.co/ProCreations/Qwen4-35B-A3B-EXL3-4.5bpw) | bundled EXL3 MTP drafter and tokenizer |
| **Qwen3.8-Flash-Next** | [`3.05 bpw`](https://huggingface.co/turboderp/Qwen3.8-Flash-Next-exl3/tree/3.05bpw_h5_ng5), [`4.05 bpw`](https://huggingface.co/turboderp/Qwen3.8-Flash-Next-exl3/tree/4.05bpw_h6_ng6) | drafter: MTP (`--mtp-dir`) or [DFlash2](https://huggingface.co/r0b0tlab/Qwen3.8-Flash-Next-DFlash2-EXL3-4.00bpw) |
| **Tencent Hy4-Flash** | [`3.0`](https://huggingface.co/0xBakeer/TandemLLM-Hy4-flash-EXL3-3.0), [`3.5`](https://huggingface.co/0xBakeer/TandemLLM-Hy4-flash-EXL3-3.5) | bundled EXL3 DFly2 drafter and tokenizer |
| **MiMo-V2.6-Flash-MOPD** | [`2.20 bpw`](https://huggingface.co/vcruz305/MiMo-V2.6-Flash-MOPD-EXL3/tree/main/2.20bpw) | **Linux only** |

Download each checkpoint into its own directory. Do not mix shards, n-gram tables
or `config.json` files from different downloads.

## What was measured on Windows, and what was not

Everything below was run on one machine: Windows 10 22H2, Ryzen 9 7950X
(AVX-512), 96 GB RAM, two Radeon RX 7900 XTX (`gfx1100`), driver
`32.0.31041.1004`, ROCm `10.1.0a20260814` SDK (Clang 23).

- **Measured:** building both `strata.exe` variants and `strata-hy4.exe`; Qwen4
  `3.05` and `4.5 bpw` answering over HTTP on one GPU, with a RAM arena, on two
  GPUs through host staging and with `--parallel 2`; Qwen3.8 `4.05 bpw` answering
  on one GPU without a drafter; Hy4 `3.0` answering with its DFly2 drafter, with
  file-backed experts and with its Band-8 RAM arena; hipBLASLt calibration.
- **Not measured:** any other GPU, driver or ROCm SDK; direct GPU-to-GPU (P2P)
  access, which that machine's runtime does not offer; contexts beyond 64K
  tokens; 8–16 GB cards; AVX2-only CPUs; the Qwen3.8 drafters (MTP, DFlash2);
  images; `--experts N`; `--peer-prefill-pipe`; MiMo.
- **No throughput numbers.** The runs were smoke tests, not benchmarks. The
  Linux guide's speed tables are Linux measurements.

---

## Step 1: Inspect the PC Before Changing Anything

```powershell
Get-CimInstance Win32_OperatingSystem | Select-Object Caption, Version, BuildNumber
Get-CimInstance Win32_Processor | Select-Object Name, NumberOfCores, NumberOfLogicalProcessors
Get-CimInstance Win32_ComputerSystem | Select-Object TotalPhysicalMemory
Get-CimInstance Win32_VideoController | Select-Object Name, DriverVersion
Get-NetTCPConnection -LocalPort 8085 -ErrorAction SilentlyContinue
```

- The PCIe link of each card (the endpoint's; Windows does not show the
  upstream bridges here):
  ```powershell
  Get-CimInstance Win32_VideoController | ForEach-Object {
      Get-PnpDeviceProperty -InstanceId $_.PNPDeviceID `
          -KeyName 'DEVPKEY_PciDevice_CurrentLinkWidth', 'DEVPKEY_PciDevice_CurrentLinkSpeed' }
  ```
- Ask the user before installing system packages or downloading large models
  (33–105 GB). Never delete or overwrite existing models.
- Do not kill unknown processes on port `8085`. Keep the server on
  **`127.0.0.1`** unless the user asks for LAN access **and** sets `--api-key`.
- After the build (Step 4), `strata-device.exe` lists the GPUs as the HIP
  runtime numbers them, with free VRAM.

## Step 2: Pick the Right `CMAKE_HIP_ARCHITECTURES` Target

Match the exact `gfx*` name the runtime reports for the card
(`strata-device.exe --list-devices`). `gfx1100` is used in the commands below.

| GPU Family | Cards | `-DCMAKE_HIP_ARCHITECTURES=` |
| --- | --- | --- |
| **RDNA3** | RX 7900 XTX / 7900 XT / 7900 GRE / PRO W7900 | `gfx1100` |
| **RDNA3** | RX 7800 XT / RX 7700 XT / PRO W7800 | `gfx1101` |
| **RDNA3** | RX 7600 / RX 7600 XT | `gfx1102` |
| **RDNA3.5 APU** | Ryzen AI Max+ 395 / Radeon 8060S / 8050S | `gfx1151` |
| **RDNA4** | RX 9070 XT / RX 9070 / Radeon AI PRO R9700 | `gfx1201` |
| **RDNA4** | RX 9060 XT / RX 9060 | `gfx1200` |

Only `gfx1100` was built and run on Windows for this guide. The Linux guide
records which of the others were validated on Linux by their owners.

## Step 3: VRAM / RAM Placement, Two GPUs, KV and Slots

The engine decides all of this by itself; this section says what to expect and
which levers exist. Sizes that were not measured on Windows are the Linux
guide's figures.

### 1. VRAM versus RAM expert placement

| Model & quant | Mode / flag | Expected system RAM | On Windows |
| --- | --- | --- | --- |
| **Qwen4 `3.05 bpw`** | automatic, 1× 24 GB | 0 GiB expert arena | Measured: all `40×256` experts (11.49 GiB) in VRAM, 0 GiB arena |
| **Qwen4 `4.5 bpw`** | `--resident all`, 1× 24 GB | ~16.9 GiB arena + ~2 GiB host | Measured: 16.94 GiB committed and GPU-registered in 5.06 s |
| **Qwen4 `4.5 bpw`** | 2 GPUs, overflow-only peer | 0 GiB expert RAM | Measured: 192 slots/layer on GPU 0, 2,560 expert pairs (4,333 MiB) on GPU 1 |
| **Qwen3.8 `4.05 bpw`** | `--resident 0` | ~2–4 GiB + page cache | Measured: served, slowly in a smoke test |
| **Qwen3.8 `3.05` / `4.05 bpw`** | `--resident all` | ~42.7 / ~56.7 GiB pinned arena | Not measured |
| **Hy4-Flash `3.08 bpw`** | `--expert-arena` (default) | ~52.3 GiB Band-8 arena + ~1.4 GiB host | Measured: 52 GiB staged in 64 s, served |
| **Hy4-Flash** | `--no-expert-arena` | ~1.5–3 GiB | Measured: served |

- **Setup agent check — Qwen4-35B `3.05 bpw` on a 24 GB card (`0 GiB` 100%-VRAM vs RAM-backed):**
  Measured on Linux `1× RX 7900 XTX` (`qwen4-35B-exl3-3bpw`): automatic 100%-VRAM (`0 GiB` RAM
  arena) saves ~`18 GiB` of host RAM and decodes ~`14%` faster (`130.3` greedy / `177.1 tok/s`
  thinking, `231.0 tok/s` with DFlash2), whereas RAM-backed direct DMA gives ~`11%` faster 8k
  prefill (`~4,645–4,692 tok/s` vs `~4,190 tok/s`) at the cost of pinning host RAM and slightly
  slower decode (`114.5–119.1` greedy / `153.1 tok/s` thinking).
  **When configuring Qwen4 `3.05 bpw` on a 24 GB card, benchmark both modes** (default 100%-VRAM
  `0 GiB` arena vs RAM-backed — for example via a higher `--reserve` — comparing 8k prefill and
  decode) **and show the user the measured performance and RAM compromise** so they can pick their
  preferred mode.

- **The n-gram (PLE) table stays on the SSD** (`--ple-io direct`, the default).
  The EXL3 table's mapped modes are Linux-only, so do not pass `--ple-io mmap`
  or `--ple-io ram` on Windows. The engine warns when direct reads measure
  slow; a local SSD is the fix.
- **GPU registration of host memory stopped at about half of RAM.** On the
  96 GB test machine `hipHostRegister` accepted a single 32 GiB region and about
  47 GiB of consecutive 1 GiB registrations before refusing. Qwen4's 16.94 GiB
  arena registers; an arena of 77 GiB did not.

### 2. Two GPUs

- Put the card in the fastest PCIe slot first in `--gpu`. The peer
  (`--peer-device`) receives only the experts that do not fit on the first card.
- **Direct P2P was not available on the test machine**: `hipDeviceCanAccessPeer`
  returned 0 in both directions with the driver runtime and with the SDK
  runtime. `--peer-p2p auto` (the default) detects this and stages through host
  memory; `--peer-p2p off` forces that path. The engine log says which one it
  chose (`P2P active` or `P2P disabled (fallback to host): ...`).
- **`--peer-prefill-pipe` was not tested on Windows.**

### 3. Reserves, KV streaming and KV formats

- **`--reserve MIB`**: free VRAM to leave on GPU 0 (`--peer-reserve` for the
  peer). The launcher's default is `2048` and every Windows run here used it.
  The Linux figures (`512` headless on Qwen4, `640` headless on Qwen3.8 — on
  Linux `2× RX 7900 XTX` with Qwen3.8 `4.05 bpw`, `512` left only `131 MiB` free
  on GPU 0 during an 8k prompt and triggered `#2065` driver-paging warnings,
  whereas `640` cleared the warning on 1 GPU with no speed loss; `1024` on tight
  2-GPU Qwen3.8 or with `--peer-prefill-pipe` on Qwen4; and `1700` for a card
  that drives a screen) were measured on Linux. On Windows the engine works
  inside the WDDM budget and prints it: `strata: Windows budgets 23748 of this
  card's 24560 MiB ...`.
- **Long context:** above `32768` tokens the engine streams KV from RAM by
  itself when the context would leave too little VRAM for the expert cache;
  `--kv-resident N` pins a VRAM window (`131072`, `65536`, `32768`). Measured:
  `--max-context 65536 --kv-resident 32768` on two GPUs. Larger contexts were
  not run.
- **`--kv`:** `q8_0` (default, Hadamard-rotated 8-bit) was used in every run.
  `fp16`, `k8v4` and `q4_0` exist in the engine but were not run on Windows.
- **8–16 GB cards and AVX2-only CPUs:** not tested on Windows. Leave
  `--expert-cache auto` and lower `--max-context` and `--prefill`. On any
  **AVX2-only (non-AVX-512BW) PC**, benchmark both `--cpu on` (automatic
  `Avx2Swz2`) and `--cpu off` (pure GPU SDMA) on the user's actual PCIe bus and
  RAM speed, and show the user the prefill/decode compromise before locking in
  the launcher (see Step 6 for Linux simulated-AVX2 measurements).

### 4. Several requests at once (`--parallel N`)

`--parallel 2..8` (`--slots`, `--batch`) keeps N conversations open and decodes
them together. Measured: `--parallel 2` with a 64K context on two GPUs answered
two concurrent requests. The per-slot VRAM costs and throughput tables in the
Linux guide are Linux measurements; nothing was benchmarked on Windows.

### 5. One GPU with every expert in VRAM

Nothing to set. With every routed expert in VRAM the engine runs each decode
step from one recorded graph. Measured on Qwen4 `3.05 bpw`: the log says
`100% VRAM resident: zero-doorbell graph`. `STRATA_EXL3_AR_GRAPH=0` turns it off
for an A/B.

---

## Step 4: Build the Engine(s)

Use an **x64 Visual Studio developer shell** (C++ workload and Windows SDK),
with Git, CMake, Ninja, Python and a Windows ROCm **development SDK**. Find the
SDK's Clang, device bitcode, HIP and hipBLAS CMake packages before building; an
`amdhip64_7.dll` in `System32` only shows that a runtime is installed there.
Set `$rocm` to the SDK root (with `bin`, `include`, `lib`). Use fresh build
directories when changing SDKs or model geometries.

```powershell
$rocm = 'C:/path/to/rocm-sdk'
$clang = "$rocm/lib/llvm/bin"
$bitcode = "$rocm/lib/llvm/amdgcn/bitcode"
$env:ROCM_PATH = $rocm
$env:HIP_PATH = $rocm
$env:HIP_DEVICE_LIB_PATH = $bitcode
$env:PATH = "$rocm/bin;$clang;$env:PATH"
$hip = @(
  '-G', 'Ninja', '-DCMAKE_BUILD_TYPE=Release',
  "-DCMAKE_C_COMPILER=$clang/clang.exe", "-DCMAKE_CXX_COMPILER=$clang/clang++.exe",
  "-DCMAKE_HIP_COMPILER=$clang/clang++.exe",
  "-DCMAKE_HIP_FLAGS=--rocm-path=`"$rocm`" --rocm-device-lib-path=`"$bitcode`"",
  "-DCMAKE_HIP_COMPILER_ROCM_ROOT:PATH=$rocm", "-DCMAKE_PREFIX_PATH:PATH=$rocm",
  '-DSTRATA_ENABLE_HIP=ON', '-DSTRATA_ENABLE_CUDA=OFF',
  '-DCMAKE_HIP_ARCHITECTURES=gfx1100', '-DSTRATA_BUILD_TESTS=OFF'
)

# Qwen4-35B-A3B
cmake -S . -B build-qwen4-exl3-hip @hip -DSTRATA_QWEN4_35B=ON
cmake --build build-qwen4-exl3-hip --target strata strata-device --parallel 4

# Qwen3.8-Flash-Next (the same executable also contains the Linux-only MiMo path)
cmake -S . -B build-hip-exl3 @hip
cmake --build build-hip-exl3 --target strata strata-device --parallel 4
```

`hipBLASLt` is optional. Configure a separate directory with
`-DCMAKE_DISABLE_FIND_PACKAGE_hipblaslt=ON` to check the build without it.
If fetching GGML is slow, use `-DSTRATA_GGML_DIR:PATH=<path>` for a local
llama.cpp source tree at the revision pinned in `CMakeLists.txt`.

Run `.\build-qwen4-exl3-hip\strata-device.exe --list-devices` and `--selftest`
before loading a model. Running `strata-device.exe` without a flag reports
the loaded HIP runtime DLL. If Windows loads a different runtime from
`System32`, put the SDK's matching `amdhip64_7.dll` and `amd_comgr.dll` beside
the executables in the **build directory**, keeping the same SDK's `bin` on
`PATH` for the math libraries and their dependencies.

### Calibrating `hipBLASLt` prefill tables

The engine reads a hipBLASLt solution table for prompt prefill when it is
given one; without it, or when a solution is refused, it falls back to its own
kernels. Calibrate when no table in `tools/hip/` matches the card and the
SDK's hipBLASLt version, or when the engine logs
`hipBLASLt solution ... was rejected by this ROCm build`.

```powershell
# in the same shell as the build (ROCM_PATH set, SDK bin on PATH);
# any Python 3.10+ works, the script needs no packages
python tools/tune_hipblaslt.py --preset qwen4 --gpu 0
```

- It finds `tune_hipblaslt.exe` in `build-qwen4-exl3-hip` or `build-hip-exl3`,
  or builds that target with `cmake` (which must be on `PATH`). Without
  `cmake` on `PATH`, build it yourself
  (`cmake --build build-qwen4-exl3-hip --target tune_hipblaslt`) and pass
  `--tuner-bin <path>`.
- It writes `%USERPROFILE%\.cache\strata\hipblaslt\<arch>-hipblaslt-<version>.txt`
  (`--out PATH` or `--write-repo` choose another place) and merges with an
  existing table of the same arch and version. `--preset` is `qwen4`,
  `qwen38`, `qwen`, `mimo` or `all`.
- The launcher then passes the table to the engine by itself
  (`--hipblaslt-tuning auto`, the default) as long as `ROCM_PATH` or `HIP_PATH`
  names the SDK: it takes the `gfx` name from `strata-device.exe
  --list-devices`, the hipBLASLt version from the SDK header, and looks in
  `%USERPROFILE%\.cache\strata\hipblaslt` and `tools\hip`. An explicit
  `--hipblaslt-tuning <path>` works as well; `off` disables the table.
- The engine log confirms it: `prefill gemm: hipBLASLt tuning enabled
  (117 rows, gfx1100, version 100401)`.
- Measured on the test machine (RX 7900 XTX, hipBLASLt 1.4.1): `--preset
  qwen4` calibrated 117 rows in 37 s (the tuner's own median 4.39× and maximum
  16.18× against `hipblasGemmEx` on its shapes), `--preset qwen38` 124 rows in
  60 s (median 4.81×, maximum 14.84×). The repo's Linux-made
  `gfx1100-hipblaslt-100401.txt` (277 rows) was also accepted by this runtime
  in a short run. These are tuner figures, not end-to-end prompt speed.

## Step 5: Speculative Decoding Setup

- **Qwen4-35B-A3B:** nothing to download. The checkpoint bundles the MTP
  weights; the launcher extracts them into `<model>\mtp-rt` on first start and
  passes `--spec 3` (change it with `--spec N`). Measured with MTP on.
  **`--no-mtp` is refused in server mode** (both on Windows and Linux); choose
  `--draft mtp` (default), `--draft dflash2`, or `--draft auto-df2`.
- **Qwen3.8-Flash-Next:** choose `--draft mtp` (default, with
  `--mtp-dir <path>`), `--draft dflash2` (`--dflash2-dir <path>`), or
  `--draft auto-df2` (`--no-mtp` is refused in server mode). Neither MTP nor
  DFlash2 was run on Windows; the Windows smoke test above had no drafter.
- **Hy4-Flash:** the DFly2 drafter is inside the model directory and loads by
  itself. Measured.

## Step 6: In-RAM Expert Packing

The engines inspect the CPU at startup and permute the experts in RAM; nothing
is written to disk. Measured on the test CPU (AVX-512): the Band-8 layout for
Qwen4's arena (`isa tier 4`) and for Hy4's arena. The AVX2 order
(`Avx2Swz2`, `STRATA_QWEN_AVX2_SWZ2=memory`) for AVX2-only CPUs was not run on
Windows.

- **Setup agent check — AVX2-only CPUs (no AVX-512BW): `--cpu on` (`Avx2Swz2`) vs `--cpu off`:**
  Measured on Linux with simulated AVX2 (`STRATA_EXL3_CPU_MAX_ISA=avx2` on
  `1× RX 7900 XTX`): `STRATA_QWEN_AVX2_SWZ2=memory` ran cleanly with zero
  crashes across Qwen4 `3.05 bpw`, Qwen4 `4.5 bpw`, and Qwen3.8 `4.05 bpw`,
  **but** an `Avx2Swz2` arena cannot use direct GPU DMA during prefill (`−22%`
  prefill on Qwen3.8 1-GPU: `1,640` vs `2,101 tok/s`), and on a fast PCIe 4.0
  x16 24 GB card pure GPU SDMA (`--cpu off`: `47.8` greedy / `43.9 tok/s`
  thinking) beat AVX2 CPU help (`40.9 / 40.9 tok/s`) on Qwen3.8. On a tighter
  simulated 16 GB card (`--reserve 8700`) running Qwen4 `3.05 bpw`, AVX2
  `--cpu on` (`116.1 tok/s` greedy) slightly beat `--cpu off` (`114.5 tok/s`).
  **On an AVX2-only (non-AVX-512BW) PC, benchmark both `--cpu on` (auto
  `Avx2Swz2`) and `--cpu off` (pure GPU SDMA) on the user's actual PCIe bus and
  RAM speed, and show the user the prefill/decode compromise before locking in
  the launcher.**

## Step 7: Start & Verify the Server

```powershell
python -m venv .venv
$py = '.\.venv\Scripts\python.exe'
& $py -m pip install -r requirements.txt -r tools/exl3/requirements.txt

$model = 'D:\models\qwen4-35B-exl3-3bpw'
$launch = @('--model-dir', $model, '--gpu', '0', '--max-context', '4096',
            '--prefill', '1024', '--reserve', '2048', '--resident', '0', '--cpu', 'off',
            '--engine-log', 'strata-exl3-windows.log')
& $py tools/run_exl3.py @launch --dry-run
& $py tools/run_exl3.py @launch
```

- Use the model directory as a whole; keep the checkpoint's matching
  `ngram_embedding.safetensors`, tokenizer and index together. Qwen4's bundled
  MTP is used automatically. `--engine-bin` selects an executable outside the
  default builds. The launcher picks the build directory from the model's
  `config.json` (`build-qwen4-exl3-hip` for `qwen4_moe`, `build-hip-exl3`
  otherwise).
- After the first smoke test, try the RAM arena with `--resident all --cpu on`
  and check available RAM first (Step 3.1).

Wait for `READY`, then check both the model listing and an actual generation:

```powershell
Invoke-RestMethod http://127.0.0.1:8085/v1/models
$body = @{
    model = 'strata'
    messages = @(@{role = 'user'; content = 'Reply exactly with OK.'})
    max_tokens = 16
    temperature = 0
    reasoning_effort = 'none'
} | ConvertTo-Json -Depth 4
Invoke-RestMethod http://127.0.0.1:8085/v1/chat/completions `
    -Method Post -ContentType 'application/json' -Body $body -TimeoutSec 120
```

Hand over to the user:

- Web UI: `http://127.0.0.1:8085`
- OpenAI base URL: `http://127.0.0.1:8085/v1` (Anthropic: `/v1/messages`)
- Model ID: the server advertises `qwen3.8-flash-next` for the Qwen EXL3 models
  and `hy4-flash-exl3` for Hy4; `--model-name <id>` changes it.
- The exact start command, the log file (`--engine-log`), and how to stop the
  server (close its window or press Ctrl+C).
- If two cards are used: `--gpu 0,1 --peer-device 1`, and what the engine log
  says about P2P (Step 3.2).

## Hy4

Hy4 is a separate experimental target and needs an OpenMP C++ toolchain:

```powershell
cmake -S . -B build-hy4-exl3-hip @hip -DSTRATA_HY4_ONLY=ON -DSTRATA_HY4_EXL3=ON
cmake --build build-hy4-exl3-hip --target strata-hy4 --parallel 4
.\build-hy4-exl3-hip\strata-hy4.exe --self-test-hip
```

After the self-test, use `tools/serve_hy4.py --model-dir <checkpoint> --gpu 0
--no-expert-arena --kv q8_0 --dry-run` first. The Linux-only file-cache
residency and pressure reports are not required for Windows inference.
Hy4 defaults to host-synchronized expert dispatch on Windows: the mapped GPU
doorbell stalled the first prompt on the test machine.

## MiMo

MiMo-V2.6-Flash-MOPD EXL3 is **Linux-only** in this fork; use the
[Linux guide](AI_SETUP_EXL3_AMD.md). Its engine sources compile into the
Windows `strata.exe`, but a Windows launch was not completed.

## What to include in a Windows report

Include the fork commit, Windows build, GPU and `gfx` target, AMD driver,
ROCm SDK version, and the runtime DLL path reported by `strata-device`.
For an inference issue, include the model/quantization, GPU ordinals, launch
flags and engine log. Separate build success, model loading and an actual
completion, and say whether the run used one GPU or host staging.
