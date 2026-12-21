# Setting up this fork with an AI assistant

For **Qwen4-35B-A3B EXL3**, **Qwen3.8-Flash-Next EXL3**, **NemoChonk Nano EXL3-INT8**, **Tencent Hy4-Flash EXL3**, or the experimental
MiMo-V2.6 EXL3 path in [nasone32/Strata-EXL3-fork](https://github.com/nasone32/Strata-EXL3-fork),
follow **[AI_SETUP_EXL3_AMD.md](AI_SETUP_EXL3_AMD.md)**.

That guide covers:
- [NemoChonk Nano 95B-A7B Preview on Linux](AI_SETUP_EXL3_AMD.md#nemochonk):
  use the `3.25bpw` revision, built-in Tekken support and bundled MTP.
  Optional images use the Q8_0 projector and `strata-vision`.
- Inspecting the user's Linux/ROCm hardware (RDNA3 `gfx11*` and RDNA4 `gfx12*`,
  8–24+ GB cards, single-GPU and dual-GPU topologies, AVX-512 CPU, and free RAM)
- Compiling `strata` (Qwen / MiMo) and `strata-hy4` (Hy4-Flash)
- Choosing between Qwen 3.05/4.05 bpw (with MTP or compressed EXL3 DFlash2) and
  Hy4-Flash 3.08 bpw and [3.56 bpw](https://huggingface.co/0xBakeer/TandemLLM-Hy4-flash-EXL3-3.5)
  (with bundled EXL3 DFly2, default-on `--expert-adapt`, and optional `--kv q8_0`; FP16 KV by default)
- Expected system RAM occupation per model/quant and fast zero-disk in-RAM Band-8 packing
- [Qwen EXL3 vision](AI_SETUP_EXL3_AMD.md#images-with-qwen4-and-qwen38-exl3):
  add `--vision cpu`, `--vision gpu` (main card), or `--vision peer` with `--peer-device 1`.
  Use `--vision-tokens N` to cap each image and `--vision-python /path/to/venv/bin/python`
  if PyTorch, NumPy and Pillow are in a separate environment. GPU mode needs ROCm
  PyTorch. Leave `--reserve` and `--peer-reserve` at the intended free headroom;
  Strata loads and warms the image encoder before it sizes the text expert cache.
  With `--parallel`, image requests take a free batch slot (`BGENI`) and decode concurrently alongside text requests.
- Starting and verifying the local OpenAI/Anthropic/Web server on `127.0.0.1:8085`
  using the minimal launchers (`run-peer.sh`, `run-hy4.sh`, `run-hy4-peer.sh`, `examples/`)

**Vision is optional and off by default.** When setting up Qwen4 or Qwen3.8
EXL3, if the user hasn't specified whether they need images, ask whether they
want text-only serving or vision. For text-only serving, omit `--vision` and
skip the PyTorch setup.

For Qwen vision, check for a suitable PyTorch environment before
installing anything. Test it on the requested CPU or AMD GPU. If none works,
create and install one for the user, verify it, and use its interpreter in the
launch command. Follow [Set up the vision Python](AI_SETUP_EXL3_AMD.md#set-up-the-vision-python)
for the probes and install steps.

Do **not** use the upstream GGUF installer (`setup.py` / `START-HERE.bat` / `setup.sh`)
to download GGUF models or prebuilt binaries when the user wants EXL3.
