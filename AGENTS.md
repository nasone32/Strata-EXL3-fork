# AGENTS.md

This fork runs **Qwen4-35B-A3B EXL3** (`3.05` / `4.5 bpw`, with bundled GPU MTP `--spec 3`, default Hadamard-rotated `--kv q8_0`, `1M` context RAM KV streaming, `--parallel 2..8`, optional 2-GPU pipeline prefill, and highly experimental `--experts 16`), **Qwen3.8-Flash-Next EXL3** (`3.05` / `4.05 bpw`, with default Hadamard-rotated `--kv q8_0`, `--parallel 2..8`, and MTP or compressed EXL3 DFlash2), and **Tencent Hy4-Flash EXL3** (`3.08` / `3.56 bpw`, with bundled GPU DFly2 and Hadamard-rotated `--kv q8_0`) — as well as upstream GGUF models — on a normal PC:
one or two AMD RDNA3/RDNA4 graphics cards (or NVIDIA on upstream GGUF paths) plus system RAM. It has C++/HIP/CUDA engines (`strata` and `strata-hy4` in `src/`, `include/`), an OpenAI- and Anthropic-compatible Python server and web app (`serve/`, `tools/run_exl3.py`, `tools/serve_hy4.py`), and minimal launchers (`run-peer.sh`, `run-hy4.sh`, `run-hy4-peer.sh`, `examples/`).

## Installing Strata for a user

- **For native Windows EXL3 on AMD (Qwen4-35B-A3B, Qwen3.8-Flash-Next, Hy4-Flash; MiMo is Linux-only):** follow [docs/AI_SETUP_EXL3_WINDOWS.md](docs/AI_SETUP_EXL3_WINDOWS.md).
- **For Linux EXL3 on AMD ROCm (Qwen4-35B-A3B, Qwen3.8-Flash-Next, Hy4-Flash, MiMo):** follow
  **[docs/AI_SETUP_EXL3_AMD.md](docs/AI_SETUP_EXL3_AMD.md)** — inspect the PC (`rocminfo`, `free -h`, `lscpu`), build
  `strata` (`-DSTRATA_QWEN4_35B=ON` into `build-qwen4-exl3-hip` for Qwen4-35B, or default into `build-hip-exl3` for
  Qwen3.8) or `strata-hy4` for the user's exact `gfx11*` or `gfx12*` target, and start on `127.0.0.1:8085` with the
  clean launchers (all RDNA3/3.5/4 kernel, prefill, default Hadamard-rotated `--kv q8_0` on Qwen EXL3,
  automatic 100%-VRAM detection, automatic Qwen4 50/50 two-GPU peer balancing `--peer-balance auto`,
  automatic C++ PCIe BAR1 P2P `--peer-p2p auto`, automatic long-context RAM KV streaming
  `--kv-resident`, multi-slot `--parallel`, online `--expert-adapt`, and fast in-RAM Band-8/`Avx2Swz2` optimizations are
  enabled by default in C++ with zero disk repack files needed; use `--reserve 512` headless on Qwen4-35B,
  `--reserve 640` headless on Qwen3.8-Flash-Next, and `--reserve 1024` on tight 2-GPU Qwen3.8 or with
  `--peer-prefill-pipe` on Qwen4; note `--no-mtp` is refused in server mode so pick `--draft mtp`, `--draft dflash2`,
  or `--draft auto-df2`; on Qwen4 `3.05 bpw` on 24 GB cards benchmark 100%-VRAM (`0 GiB` arena) vs RAM-backed and on
  AVX2-only CPUs benchmark `--cpu on` (auto `Avx2Swz2`) vs `--cpu off` and show the user the compromise; encourage
  `--kv q8_0` on Hy4 to save ~2.72 GiB VRAM at 500k context using Hadamard rotations, and treat `--experts 16` as
  highly experimental for trading speed for quality).
- **For upstream GGUF installs:** see [docs/INSTALL.md](docs/INSTALL.md) and [docs/UPSTREAM_README.md](docs/UPSTREAM_README.md).
- Never expose the server beyond `127.0.0.1` without `--api-key`. As an alternative to shell commands, Strata's MCP
  server ([docs/MCP_SERVER.md](docs/MCP_SERVER.md)) offers management tools.

## Working on the code

- How the engine works, every measured number, the API and all settings: [docs/DETAILS.md](docs/DETAILS.md) and
  the [paper](docs/paper/Strata-Paper.pdf).
- AMD (HIP) build and validation: [docs/AMD_HIP.md](docs/AMD_HIP.md); multi-GPU: [docs/MULTI_GPU.md](docs/MULTI_GPU.md).
- Setup's own tests run without a GPU or downloads: `python tools/test_setup_<name>.py` (for example
  `tools/test_setup_amd.py`, `tools/test_setup_choices.py`, `PYTHONPATH=tools python tools/test_run_exl3.py`).
- Keep the docs' style: plain words, measured numbers with what they were measured on, no claims without a
  measurement.

## Contributing a change or report

- Search the open issues and pull requests first, and add to a thread that already covers your point.
- Open an issue with the form that fits (bug report, feature request or question).
- One change per pull request. Say what it changes and what it leaves alone.
- A new feature is opt-in, and the default path stays byte-identical to the last release. Say how you checked.
- Build every backend a file touches (CUDA, HIP, SYCL) before asking for review.
- Change a default only where you measured it faster, and show the numbers with what they were measured on.
- A report from hardware the maintainers do not have is welcome. Follow
  [docs/COMMUNITY_BENCHMARKS.md](docs/COMMUNITY_BENCHMARKS.md), compare against a same-day run of the build you are
  testing, and say what you did not test.
- Open test requests and the hardware that is wanted are listed in [docs/TEST_REQUESTS.md](docs/TEST_REQUESTS.md).
