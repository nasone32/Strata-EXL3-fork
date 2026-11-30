# Setting up this fork with an AI assistant

For **Qwen3.8-Flash-Next EXL3**, **Tencent Hy4-Flash EXL3**, or the experimental
MiMo-V2.6 EXL3 path in [nasone32/Strata-EXL3-fork](https://github.com/nasone32/Strata-EXL3-fork),
follow **[AI_SETUP_EXL3_AMD.md](AI_SETUP_EXL3_AMD.md)**.

That guide covers:
- Inspecting the user's Linux/ROCm hardware (RDNA3 `gfx11*` and RDNA4 `gfx12*`,
  8–24+ GB cards, single-GPU and dual-GPU topologies, AVX-512 CPU, and free RAM)
- Compiling `strata` (Qwen / MiMo) and `strata-hy4` (Hy4-Flash)
- Choosing between Qwen 3.05/4.05 bpw (with MTP or compressed EXL3 DFlash2) and
  Hy4-Flash 3.08 bpw and [3.56 bpw](https://huggingface.co/0xBakeer/TandemLLM-Hy4-flash-EXL3-3.5)
  (with bundled EXL3 DFly2, default-on `--expert-adapt`, and optional `--kv q8_0`; FP16 KV by default)
- Expected system RAM occupation per model/quant and fast zero-disk in-RAM Band-8 packing
- Starting and verifying the local OpenAI/Anthropic/Web server on `127.0.0.1:8085`
  using the minimal launchers (`run-peer.sh`, `run-hy4.sh`, `run-hy4-peer.sh`, `examples/`)

Do **not** use the upstream GGUF installer (`setup.py` / `START-HERE.bat` / `setup.sh`)
to download GGUF models or prebuilt binaries when the user wants EXL3.
