# Hy4 Flash from the EXL3 checkpoint (experimental, text only)

`strata-hy4` opens the Hy4 Flash **EXL3 checkpoint directory** (`config.json` and safetensors) as
well as the split Q4_K_M GGUF of [HY4_FLASH.md](HY4_FLASH.md). A directory as the model selects
the EXL3 loader. A file still selects the GGUF. Both paths use the same Hy4 model architecture,
but the weights and quantized kernels differ, so logits and generated tokens can differ.

## Build

`STRATA_ENABLE_HY4` and `STRATA_HY4_ONLY` are both off by default, so a build that does not set
them compiles no Hy4 code, and `setup.py` does not set them. Inside that opt-in block
`STRATA_HY4_EXL3` is on by default: the Hy4 runner also opens the directory.
`-DSTRATA_HY4_EXL3=OFF` gives a GGUF-only runner. It cannot open the directory or take
`--exl3-cpu`, `--verify-exl3` and `--expert-ram-mib`, and names `STRATA_HY4_EXL3` when it refuses
one. The other requirements are those of [Build and run](HY4_FLASH.md#build-and-run): Linux x86-64
with AVX2, FMA and F16C, OpenMP, no llama.cpp.

```sh
# HIP GPU build (RDNA3 gfx1100/gfx1101/gfx1102/gfx1151 or RDNA4 gfx1200/gfx1201).
cmake -S . -B build-hy4-exl3-hip -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_HY4_ONLY=ON -DSTRATA_HY4_EXL3=ON -DSTRATA_ENABLE_HIP=ON \
  -DCMAKE_HIP_ARCHITECTURES=gfx1100 \
  -DCMAKE_HIP_COMPILER=/opt/rocm/bin/amdclang++ -DCMAKE_PREFIX_PATH=/opt/rocm
cmake --build build-hy4-exl3-hip --target strata-hy4

# CPU only: the same without the four HIP options
cmake -S . -B build-hy4-exl3-cpu -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_HY4_ONLY=ON -DSTRATA_HY4_EXL3=ON
cmake --build build-hy4-exl3-cpu --target strata-hy4
```

The GPU path targets wave32 AMD RDNA3 / RDNA3.5 (`gfx11*`) and RDNA4 (`gfx12*`) HIP GPUs (16x16x16
WMMA prefill and `fdot2` trellis GEMVs). To start the OpenAI/Anthropic/Web server on port `8085`,
use `./run-hy4.sh --model-dir /path/to/hy4-flash-exl3` (1 GPU) or
`./run-hy4-peer.sh --model-dir /path/to/hy4-flash-exl3` (2 GPUs). `strata-hy4 --self-test` runs the
runner's small tests without a model or a GPU; in an EXL3 build they include the loader's JSON,
ring and kv_b split tests. `strata-hy4 --self-test-hip` needs a HIP GPU and also runs the expert
cache's kernels on four synthetic experts.

## The checkpoint

The directory holds `config.json` (`model_type` `hy_v4_flash`, `quantization_config.quant_method`
`exl3`), `model.safetensors.index.json` with its shards, and one `engram.layers.<idx>.safetensors`
per Engram module (format `exl3_ngram_trellis`, `mul1` codebook). The runner is written for one
geometry, the 42-layer text model with 512 experts and a 1,048,576-token context, and refuses any
other value instead of approximating it.

The pack measured for this page is
[`0xBakeer/TandemLLM-Hy4-flash-EXL3-3.0`](https://huggingface.co/0xBakeer/TandemLLM-Hy4-flash-EXL3-3.0):
Tencent's Hy4-flash at 3.08 bits per weight, 103.1 GB to download, 40.9 GB of it the four Engram
tables. `strata-hy4 <dir> --check` reported for it on 2026-11-27:

| What the loader found | |
| --- | ---: |
| Dense trellis projections | 3,537 MiB |
| BF16 matrices | 1,198 MiB |
| Host copies the loader made | 1,437 MiB |
| Routed experts | 20,992 in 41 layers |
| Their trellis, by the runner's count | 51.9 GiB |
| Vocabulary | 120,832 tokens |

The pack also holds a vision tower (`vit.*`) and the DFly2 drafter (`model.dfly_layers.*`). The
vision tower is not loaded; `--draft` takes the drafter from the directory (below).

## How it runs

**GPU-resident forward by default on `--gpu N`.** With `--gpu N` on an EXL3 directory, all 42
decoder layers, the hyper-connection mixers, RMSNorms, the Engram gate, the sparse indexer, split-K
MLA and sliding-window attention, and `lm_head` stay in VRAM on `src/program/hy4_gpu.hip` (4,529 MiB
of weights and scratch on device 0: dense trellises decoded through RDNA3 `fdot2`, `kv_b` and
Engram projections in planar Q8_0 through `sdot4`, FP16 routers and FP16 KV by default). A mapped-doorbell
producer/worker pipeline (`HY4_DOORBELL=0` falls back to per-layer host sync) lets the main thread
enqueue all 42 layers onto the main stream uninterrupted while a persistent MoE worker dispatches
GPU 0 cached hits on a dedicated `moe_st` stream concurrently with Peer GPU 1 and the CPU tier. Only
the pre-step token/Engram lookups, per-layer routed expert dispatch, and the final 4-byte greedy
token id cross PCIe (`HY4_GPU_RESIDENT=0` or `--verify-exl3` selects the earlier per-product
round-trip path).

**Routed experts stay in the files (or `--expert-arena`).** Without the opt-in
[expert caches](#hot-experts-in-vram-opt-in) all 16 selected experts of a MoE layer run on the CPU
tier from the mapped safetensors (or the 52 GiB `--expert-arena` RAM copy). `--expert-ram-mib N`
gives the file-backed tier an N MiB repack budget; `--warm-experts` faults the expert files into
system RAM before prefill.

**Configurable VRAM reserves and `auto` cache sizing.** `--vram-reserve-mib N` (default 512 MiB,
plus 512 MiB reserved for the drafter when `--draft` is set) and `--peer-reserve-mib N` (default
1,792 MiB for a display peer card) set the free VRAM floor checked at setup. `--expert-cache auto`
and `--peer-cache auto` pick the most cached experts per MoE layer that fit above those reserves
(180 main / 214–215 peer on serial runs, 175 main / 214–215 peer with `--draft`, on two 24 GB
RX 7900 XTX cards). `--profile-buckets` prints the free VRAM of each card after setup.

Startup on this machine (Ryzen 9 7950X, 16 threads, two runs of `--check`) took 9.7 s, 9.2 to 9.3 s
of it the `kv_b_proj` split.

## Run and check

```sh
dir=/path/to/hy4-flash-exl3
HIP_VISIBLE_DEVICES=0 python tools/run_hy4.py "$dir" \
  'What is 2+2? Answer briefly.' --reasoning-effort no_think \
  --engine build-hy4-exl3-hip/strata-hy4 --gpu 0 --generate 32
```

`tools/run_hy4.py` takes the directory. It reads the tokenizer from `tokenizer.json`, which has to
declare Hy4's pre-tokenizer exactly; the chat template from `chat_template.jinja`, else from
`tokenizer_config.json`; and the EOS id from `config.json` and, when they are present,
`generation_config.json` and `tokenizer_config.json`, which have to agree on one. It needs `regex`
and `jinja2`. `--gpu` is the ordinal after `HIP_VISIBLE_DEVICES` filtering. `--threads` defaults
to 16, `--prefill-batch` to 2048 (clamped to 8 on GGUF files, non-resident paths, and prompts of at
most 64 tokens) and `--generate` to 32. `--raw` sends the prompt without the
template. The output is greedy, one sequence.

```sh
# Load and validate the directory. No GPU and no upload.
build-hy4-exl3-hip/strata-hy4 "$dir" --check
# The pack through the kernels that serve it.
HIP_VISIBLE_DEVICES=0 build-hy4-exl3-hip/strata-hy4 "$dir" --verify-exl3 --gpu 0
# Only the CPU part of that, on any EXL3 build.
build-hy4-exl3-cpu/strata-hy4 "$dir" --verify-exl3 --exl3-cpu
```

`--check` validates every tensor, dtype, shape, bitrate and hash parameter the loader reads, prints
the sizes in the table above, and ignores the placement flags.

`--verify-exl3` needs no prompt and stops at the first failure. On the CPU it reconstructs real
tensors and compares their hashes with values from an independent audit, and checks the Engram rows
a fixed prompt hashes to, and rows decoded from the file, against the audit. With `--gpu` it also
pushes real projections through the device GEMV against the scalar decode (relative error under
1e-3), the two BF16 halves of `kv_b` against the host rows (under 1e-5), and routed experts of
layer 1 through the CPU tier against the scalar chain. Without a GPU it prints that the kernel
checks were skipped.

With an [expert cache](#hot-experts-in-vram-opt-in) on, `--verify-exl3` also reads one cached expert
of every MoE layer back from each device and compares it byte for byte with the pack, then runs
each device's eight top-ranked experts of layer 1 through its chain: against the scalar chain
(relative error 1.0 to 2.2e-4), against the CPU tier, and in other groupings of the same routes
(0 differing of 36,864 values). It passed on both cards below, with 160 main and 208 peer slots.

On the directory `--verify-experts` needs an expert cache. While generating, it runs every
selection through the CPU tier a second time and holds each GPU row to a relative L2 distance of
0.1 from the tier's row, each token's combined expert output to the sum of its routes' deviations,
and the tier's own rows to the same bits in the split and the all-CPU jobs. It is slow. On the
43-token prompt with both caches it checked 56,106 GPU routes, with a worst relative error of
0.027, and 2,934 CPU-tier rows were the same bits in both jobs.

`python tools/test_run_hy4.py` covers the wrapper's handling of a directory without a model or a
GPU.

## Hot experts in VRAM (opt-in)

The caches are off by default. With them the most frequently routed experts of each MoE layer sit
in VRAM exactly as the pack stores them (native K3 trellis, `mul1` codebook, nothing reconstructed)
and run their whole FFN chain on their card: the gate and up products, the layer's clamped SwiGLU
and the down product.

```sh
# 1. A route profile, on text like the workload. One run writes one file.
HIP_VISIBLE_DEVICES=0 python tools/run_hy4.py "$dir" 'Explain how a hash map works.' \
  --engine build-hy4-exl3-hip/strata-hy4 --gpu 0 --generate 64 --record-routes hy4-routes.txt
# 2. The 160 hottest experts of each layer on GPU 0, the next 208 on GPU 1.
HIP_VISIBLE_DEVICES=0,1 python tools/run_hy4.py "$dir" 'What is 2+2? Answer briefly.' \
  --reasoning-effort no_think --engine build-hy4-exl3-hip/strata-hy4 --gpu 0 \
  --expert-cache 160 --peer 1 --peer-cache 208 --expert-profile hy4-routes.txt
# 3. The caches through their kernels, on each card.
HIP_VISIBLE_DEVICES=0,1 build-hy4-exl3-hip/strata-hy4 "$dir" --verify-exl3 --gpu 0 \
  --expert-cache 160 --peer 1 --peer-cache 208 --expert-profile hy4-routes.txt
```

`tools/run_hy4.py` passes these flags through. `--peer` is an ordinal after `HIP_VISIBLE_DEVICES`
filtering, like `--gpu`, and has to name a different card. Omit both peer flags to cache on the
main GPU alone.

**The flags.** `--expert-cache N` puts the N hottest experts of every MoE layer on the `--gpu`
card, so it needs `--gpu`. `--peer P --peer-cache M` puts the next M on card `P`; the two go
together. N and M are slots per layer, the same for all 41 layers, and at most 512 together. A
cache needs `--expert-profile FILE`; without one the runner stops and names `--record-routes`. A
build without HIP cannot hold a cache: `--expert-cache` and `--peer` are refused there. At the end
of a run the runner prints how many selections each tier served.

**Calibrating the profile.** `--record-routes FILE` counts how often each of a layer's 512 experts
was selected, on the prompt and on the generated tokens: one line `strata-hy4-routes-v1`, then one
line of 512 counts per MoE layer. Record on text like your workload. The runner ranks each layer's
experts by these counts, the lower id first on a tie, and the main GPU takes the first N. Another
header, a truncated file, data after the last layer or a layer without a selection stops the run.

The profile measured here is the sum of eight such files, from eight other prompts (questions,
code, German and Chinese text, 64 tokens each; 547,104 selections), recorded with the uncached
runner and added outside it. It is in `build-hy4-exl3-peer/evidence/hy4-routes.txt`. By its own
counts the top 160 experts of each layer take 74.3% of the selections, and the top 376, the next
size the recording printed, 97.6%. On the timed prompt below, which it never saw, 160 and 208
slots left 4.97% of the selections to the CPU tier, and 160 slots on the main GPU alone served
71.07%. So the share a cache serves depends on the profile and on the text.

**What a cache does not hold.** Every other expert falls back to the CPU tier and is read from
the files, as without the caches. When a layer call has both kinds, the CPU tier works in the
background while the two devices run their chains; when it has no cached expert, the call runs on
the tier alone, as before. The router weights are applied in the same order as without the caches,
and a prompt tile sends the routes of its tokens to each device as one chain. The slots stay as
uploaded: nothing is promoted or evicted during a run.

**No copy between the cards.** Each device's cache owns its scratch (17 MiB), its stream and its
pinned host buffers. A chain reads its activation rows from host memory and writes its rows back
to host memory. The peer card never copies to or from the main GPU, and P2P is not used. Both
devices' chains are started before either is waited for.

**Reserve, and the display card.** A cache is one device block, reserved before the first expert
goes up. The runner stops when the cache plus 2,048 MiB of reserve and 64 MiB for setup would not
fit in the free VRAM. It stops before anything is uploaded and names the most slots per layer that
would fit. One slot per layer is 104.5 MiB, a 2.55 MiB expert in each of the 41 layers: 160 slots
are 16,720 MiB and 208 are 21,736 MiB. On this machine, after the dense upload, the headless card
had 19,300 MiB free and fits at most 164 slots per layer. The display card had 24,356 MiB free and
fits at most 212. Asking for 166 on the headless card is refused with the free memory, the
17,347 MiB the slots would take, and "at most 164 per layer fit".

As with the dense weights, the reserve is a sizing check at startup, not a floor the desktop keeps
afterwards. The display card was the peer in every run on this page. With 160 and 208 slots,
2,578 MiB were left free on the headless card and 2,618 MiB on the display card after setup, so
take fewer peer slots if the desktop needs more. `--profile-buckets` prints the free VRAM of each
card after setup.

**Close to the CPU tier, not the same.** A cached expert's row is not bit-identical to the CPU
tier's row for the same activation. The tier rounds each Hadamard-transformed activation row to
int8 with one scale, the device chain keeps fp32 from the activation to the row. In
`--verify-exl3` the device rows were within 1.0 to 2.2e-4 (relative L2 distance) of the scalar CPU
reference, and the CPU tier's rows 1.5 to 2.7e-2 from it, which is also how far the two are apart.
At the output, against a run without caches on the same prompt:

| Expert placement | Cosine similarity of the final prompt logits | Largest logit change | Token ids of 48 that differ |
| --- | ---: | ---: | ---: |
| 160 on the main GPU | 0.9964 | 1.08 | 1, the twelfth |
| 208 on the peer | 0.9978 | 0.67 | 1, the twelfth |
| 160 on the main GPU and 208 on the peer | 0.9972 | 0.91 | 0 |

The largest logit is 21.68 and the top token was the same in every run. Expect differences of
this size in the logits and, on some prompts, a different greedy token.

### Measured on two RX 7900 XTX cards

Two RX 7900 XTX (gfx1100, 24 GB) on a Ryzen 9 7950X with 16 threads. The headless card at 03:00.0
was `--gpu 0`, with the dense weights and the main cache; the display card at 09:00.0 was
`--peer 1`. One 43-token prompt, then 47 decode steps, with the default 8-token prompt tiles, no
`--warm-experts` and the default 0 MiB repack cache. Each arm ran twice back to back and its
second run is reported, in each of two rounds on a quiet machine. Timings exclude model load and
upload. The logs are in `build-hy4-exl3-peer/evidence/`, and `VALIDATION.md` there is the index.

| Expert placement | Prefill of 43 tokens (s) | 47 decode steps (s) | ms per step | Decode tok/s | CPU tier / main / peer selections |
| --- | ---: | ---: | ---: | ---: | ---: |
| No cache, the binary before this change | 3.79, 3.41 | 6.25, 6.24 | 133, 133 | 7.52, 7.53 | 59,040 / 0 / 0 |
| No cache, the new binary | 3.83, 3.12 | 7.49, 5.57 | 159, 118 | 6.28, 8.44 | 59,040 / 0 / 0 |
| 208 on the peer, none on the main GPU | 3.58, 3.63 | 6.41, 6.42 | 136, 137 | 7.33, 7.32 | 12,332 / 0 / 46,708 |
| 160 on the main GPU, 208 on the peer | 2.06, 2.06 | 4.02, 4.02 | 86, 85 | 11.68, 11.71 | 2,934 / 41,929 / 14,177 |

The two rounds ran on a build that differs from the final sources only in a guard, which acts
when a layer call fails. With every expert on the CPU the same 47 steps took 5.57 s in one round
and 7.49 s in the other, so a second of run-to-run difference is noise on this machine. With both
caches a step took 85 to 86 ms instead of 133 ms, 1.55 times faster, and the prompt took 2.06 s
instead of 3.4 to 3.8 s. Uploading the 15,088 cached experts took 5.2 to 5.3 s, after earlier
runs had read the same files; a cold upload was not measured.

**The peer alone did not speed up decode.** With 208 slots on the display card and none on the
main GPU, 79.11% of the selections ran on the peer, but a step took 136 to 137 ms, no better than
the 133 ms without caches and inside the spread of the no-cache arms. The wall buckets of the
second round show where the time went. The peer's chains took 46.2 ms of each 136.6 ms step, about
the 47.6 ms the CPU tier's MoE work took without caches. With both caches the expert wait was
25.6 ms, the host MoE path 5.7 ms instead of 47.6, and the dense round trips 47.2 ms instead of
74.7, of an 85.3 ms step. So on this prompt the gain did not come from the peer card.

**Later rounds.** A third round on the final sources gave 5.87 s without caches (125 ms per
step), 6.15 s for the earlier binary (131), 6.36 s with the peer alone (135) and 4.02 s with both
caches in its first run (86). The both-caches arm's reported second run took 7.25 s while another
build was loading the CPU; the log holds the pressure record. With other builds running on the
machine, both caches took 4.96 s in two reported runs (106 ms per step) against 7.48 to 7.61 s
without caches (159 to 162 ms), on the binary built from the whole tree. The main GPU alone was
timed only under that load: 5.06 to 5.16 s (108 to 110 ms per step) against 7.57 to 8.12 s
without caches (161 to 173 ms). It was not timed on a quiet machine, so this page does not say
how much the peer adds on top of the main cache.

**The uncached path is unchanged.** Without the caches the new binary gave the same final logits,
byte for byte, and the same token ids as the earlier one on two prompts of 34 and 43 tokens, on
three builds made during the work. The GGUF path did too, without caches and with its own 48/80
Q4_K caches.

## The owned expert arena and the runtime placement (default on; opt-out via `--no-expert-arena` / `--no-expert-adapt`)

**`--expert-arena`** (enabled by default on EXL3 GPU runs; pass `--no-expert-arena` to stay file-backed) stages every routed expert in owned RAM before the first token: 20,992
records, 52 GiB, read from the files one layer at a time and every byte compared with them. On
AVX-512 CPUs, staging also permutes each expert's 16×16 tiles in L2 into Strata's canonical
`Band-8` tile order (`include/strata/core/exl3_band8_permute.hpp`; `--no-band8` or `HY4_BAND8=0`
keeps native file order), which both the AVX-512 VBMI CPU tier and the RDNA3 grouped `fdot2` GPU
caches stream sequentially (`768` contiguous bytes across 8 waves per `kt` step, bit-identical to
native order). From then on the CPU tier (with `0` runtime repacks) and every device fill read the
arena, and the runner advises the file pages away. It stands in for `--expert-ram-mib`; the two
together are refused, as a second host copy. On the two RX 7900 XTX cards a 43-token prompt and 16
emitted tokens gave the same final logits and token ids as the file-backed path, byte for byte, and
fetched nothing from disk after setup. Staging took 4.0 s while the file pages were in the page
cache and 24.8 to 25.1 s once they had been released (`build-hy4-exl3-peer/evidence/arena/02_arena_only.txt`,
2026-11-27).

**`--expert-adapt`** (enabled by default whenever `--expert-arena` and GPU expert caches are active; pass `--no-expert-adapt` for static placement) lets the GPU caches fill and replace at run time, from the arena, after `--expert-profile` populates the initial VRAM slots at startup (without `--expert-profile`, the caches start empty). Per MoE layer it keeps a usage count for every expert. A route
adds one, and a layer's counts age by 0.7 once every four calls of that layer. A routed expert
without a slot takes an empty one once it has been routed twice, the main GPU's before the peer's.
Every fourth call of a layer the hottest experts without a slot replace the coldest residents, at
most four a round, when they lead them by 1.5. A fill copies the record into pinned staging and the
device copy runs on a stream of its own; the expert is resident from the first later call at which
the copy has landed. When that is is the device's timing.

Which tier computes an expert changes its row by about 2%, so a runtime-placed run's logits are not
a static placement's, and the twelfth token of the 43-token prompt differed between the two
(`evidence/arena/07_timed_arena.txt`). Identical runs made the same decisions on this machine
(`evidence/arena/a1` against `a2`, `a3` against `a4`); that is an observation. From empty caches
with 160 and 208 slots, 47 decode steps made 6,046 compulsory fills and no replacement at 86 to
87 ms a step, the speed of the static caches, against 116 without caches; with 48 and 48 slots and
192 generated tokens, 4,019 replacements (`05_adapt_empty_48.txt`, `06_adapt_small_bat192.txt`,
`07_timed_arena.txt`). With 8 and 8 slots, the 43-token prompt and 23 decode steps made 656
compulsory fills and 693 replacements in 287 rounds, in every layer (`evidence/spec_adapt/b0`).

**`--adapt-log FILE`** journals every fill and replacement while `--expert-adapt` runs, one line
each: `window phase layer action device slot expert`, the phase `P` for a prompt tile and `D` for a
decode token. At the end of the run the runner lands every fill still in flight and appends one
summary line, `# hy4 adapt log end: ...`, with the counters and two digests, over the usage counts
and over which device holds which expert. Two runs that made the same decisions and saw the same
fills land have byte-identical logs.

### `--draft` with the bundled DFly2 drafter (GPU-resident on `--gpu`)

`--draft` takes the checkpoint directory itself (or the BF16 sidecar file). When the GPU-resident
forward is active on `--gpu`, the bundled EXL3 DFly2 drafter runs end-to-end on `--gpu`: its 44
non-`kv_b` `mul1` trellis linears (attention K5, MLPs/fusion/correction K3) go straight to VRAM as
stored without reconstructing the 1.69 GB host FP16 arena, and only the 5 `kv_b_proj` linears
(`[14336, 512]`) are reconstructed and split into planar Q8_0 `k_b` (`[512, 192]` transposed) and
`v_b` (`[256, 512]` with fused sigmoid gate). Total DFly2 VRAM is **404 MiB** (loaded in **0.47 s**,
leaving 670 MiB free on GPU 0 alongside 175 main + 215 peer cached experts). `embed_tokens.weight`
is mapped read-only from host memory (`hipHostRegisterReadOnly`, 0 B VRAM, 0 host syncs per round),
and the target's committed hidden and 5-layer sparse selections (`{25, 29, 33, 37, 41}`) stay in
VRAM with zero D2H tap readbacks. Setting `HY4_DFLY_CPU=1` or `HY4_SPEC_DUMP` (or passing a BF16
sidecar file) falls back to the CPU drafter.

On the 43-token prompt (`promptB.txt`, 48 tokens generated, 18 rounds, `HY4_VERIFY_DFLY_GPU=1`),
GPU DFly2 against CPU DFly2 measured **0.999974** mean step-0 corrected-hidden cosine similarity
(max relative L2 **0.00912**) and **54/54 (100.0%)** top-1 draft token agreement. Across
`--spec-block 4,6,8,auto` (`tools/hy4_spec_parity.py --journal`, static 175/215 caches), all
**48/48** emitted token ids matched serial decode and all **48/48** serial logits rows were
bit-for-bit identical to their verify window rows (`0` differing).

`--spec-block auto` runs an online EMA block-width controller over `w ∈ {3, 4, 5, 6}`, tracking
per-position conditional acceptance and empirical round latency to narrow to `b3`/`b4` on low-hit
prose and widen to `b5`/`b6` during high-acceptance code and proof stretches.

#### Measured GPU-resident forward & GPU DFly2 speed (2× RX 7900 XTX, Ryzen 9 7950X, 16 threads)

Measured on 2026-11-28 with `--gpu 0 --expert-arena --expert-cache auto --peer 1 --peer-cache auto --expert-profile build-hy4-exl3-peer/evidence/hy4-routes.txt`
(`Band-8` expert arena + mapped-doorbell MoE pipeline; `180/215` slots on serial, `175/215` slots
with `--draft`, warm OS Engram page cache). Net decode tok/s is `(emitted - 1) / decode_wall_s`
(excluding the first token produced by prefill; total `emitted / decode_wall_s` in parentheses):

| Workload | Mode | Prefill tok/s | Accept % | Draft ms/round | Verify ms/round | Net decode tok/s (emitted/s) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `promptB.txt` (43 prompt, 48 gen) | Serial (`n=1`) | 130.8 | — | — | 30.5 ms/step | **32.7** (33.4) |
| `promptB.txt` (43 prompt, 48 gen) | GPU DFly2 `b4` | 127.7 | 55.6% | **3.8** | **45.1** | **53.4** (54.5) |
| `promptB.txt` (43 prompt, 48 gen) | GPU DFly2 `b6` | 129.2 | 41.6% | 5.2 | 53.1 | **50.4** (51.5) |
| `promptB.txt` (43 prompt, 48 gen) | GPU DFly2 `auto` | 129.9 | 56.9% | **3.6** | **43.2** | **52.9** (54.0) |
| `promptB.txt` + `--expert-adapt` | GPU DFly2 `b4` | 123.7 | 55.6% | 3.8 | 46.4 | **52.0** (53.1) |
| `promptB.txt` + `--expert-adapt` | GPU DFly2 `auto` | 124.8 | 56.9% | 3.6 | 45.6 | **50.3** (51.4) |
| Prose OS VM (51 prompt, 128 gen) | Serial (`n=1`) | 128.1 | — | — | 31.1 ms/step | **32.1** (32.4) |
| Prose OS VM (51 prompt, 128 gen) | GPU DFly2 `b4` | 127.8 | 33.0% | 3.8 | 46.5 | **39.4** (39.8) |
| Prose OS VM (51 prompt, 128 gen) | GPU DFly2 `b6` | 130.2 | 21.9% | 5.2 | 56.1 | **33.9** (34.2) |
| Prose OS VM (51 prompt, 128 gen) | GPU DFly2 `auto` | 128.6 | 37.1% | **3.5** | **45.4** | **39.9** (40.2) |
| Python LRU Cache (58 prompt, 128 gen) | Serial (`n=1`) | 129.8 | — | — | 32.7 ms/step | **30.6** (30.8) |
| Python LRU Cache (58 prompt, 128 gen) | GPU DFly2 `b4` | 128.9 | 77.4% | **3.6** | **51.0** | **59.6** (60.1) |
| Python LRU Cache (58 prompt, 128 gen) | GPU DFly2 `b6` | 128.8 | 62.7% | 5.0 | 62.9 | **58.4** (58.9) |
| Python LRU Cache (58 prompt, 128 gen) | GPU DFly2 `auto` | 129.0 | 77.0% | 4.1 | 57.0 | **61.1** (61.6) |
| Math Induction Proof (`no_think`, 128 gen) | Serial (`n=1`) | 126.7 | — | — | 32.1 ms/step | **31.1** (31.4) |
| Math Induction Proof (`no_think`, 128 gen) | GPU DFly2 `b4` | 126.5 | 69.9% | 3.8 | 48.6 | **59.1** (59.6) |
| Math Induction Proof (`no_think`, 128 gen) | GPU DFly2 `b6` | 126.5 | 54.4% | 5.1 | 58.1 | **57.4** (57.8) |
| Math Induction Proof (`no_think`, 128 gen) | GPU DFly2 `auto` | 128.5 | 71.4% | 4.0 | 50.1 | **61.8** (62.3) |
| Math `<think>` (`high`, 69 prompt, 128 gen) | Serial (`n=1`) | 125.8 | — | — | 32.0 ms/step | **31.3** (31.5) |
| Math `<think>` (`high`, 69 prompt, 128 gen) | GPU DFly2 `b4` | 123.7 | 47.5% | 3.8 | 48.0 | **46.3** (46.6) |
| Math `<think>` (`high`, 69 prompt, 128 gen) | GPU DFly2 `b6` | 125.5 | 32.6% | 5.2 | 57.7 | **41.2** (41.5) |
| Math `<think>` (`high`, 69 prompt, 128 gen) | GPU DFly2 `auto` | 123.0 | 47.2% | 3.9 | 48.4 | **46.7** (47.1) |

#### High-speed WMMA batched prefill (`M = 2048` chunks, 8K & 16K context)

On RDNA3 (`gfx1100`) with the GPU-resident EXL3 forward, prompts longer than 64 tokens with
`--prefill-batch > 8` (default `--prefill-batch 2048`; `HY4_FAST_PREFILL=0` disables it) run through
`src/program/hy4_prefill.hip`:

- **Rank-major tail lending (`lend_tail` / `restore_tail`):** `HipExl3Experts` stores slots in
  rank-major order (`(slot * 41 + layer) * 2.55 MiB`, 104.5 MiB per rank). Before prefill, GPU 0
  temporarily lends up to `R = 8` tail ranks (836 MiB) to house a 778 MiB region-aliased prefill
  workspace (`+0 MiB` extra GPU 0 allocation), while Peer GPU 1 lends 0 ranks and keeps a 189 MiB
  workspace inside its 1,792 MiB desktop reserve. After the final prompt chunk, `restore_tail`
  restores the evicted experts from `--expert-arena` in ~60–68 ms before decode or DFly2 starts.
  Prompts of 64 tokens or fewer keep running 8-token tiles with 0 lent ranks and 0 ms restore.
- **WMMA dense, Flash-MLA, indexer, and MoE kernels:** Dense K5/K3 trellis projections reconstruct
  into a reusable 96.4 MiB FP16 slab (`128×128` tile butterfly) and execute `BK=64` grouped RDNA3
  WMMA GEMMs (`v_wmma_f32_16x16x16_f16_w32`). Per-head planar Q8_0 `k_b` and gated `v_b` run
  batched strided `64×64` WMMA. Attention runs a unified causal `16 heads × 32 keys` WMMA Flash-MLA
  kernel that stages `c_kv` into LDS once per 32-key tile, re-reads `S.kv` in LDS for `P·V` with
  zero extra global V reads, and folds per-head attention sinks at writeout. Sparse layers (`pos >=
  2048`) pool 4-token groups in parallel and score completed groups in 256-query batches via WMMA
  before radix top-511 selection, latching the final prompt token's 5 DFly2 tap layers (`{25, 29,
  33, 37, 41}`) directly into `committed_sel_d`. Routed MoE sorts active groups by row count and
  runs clamped K3 `mul1` `routed_wmma` (`ROW_TILES ∈ {1, 2, 4}`, `stg_slots = 9`, `K = 32` paired
  MMA, `Band-8` and `Native`) + bucketed `rdna_k3_grouped` (`MAX_ROWS ∈ {1, 2, 4, 8, 16}`) across
  GPU 0 resident hits, Peer GPU 1 with on-card BF16 weighted folding (`6 MiB` D2H per 2,048-token
  chunk instead of `192 MiB`) and a 4-CU low-priority inter-layer clock-warmth pulse, AVX-512
  `Band-8` CPU background assist on cold overflow tail groups, and a persistent 4-thread dual-CCD
  non-temporal background `PrefillStager` (`src/program/hy4_prefill_stager.cuh`, `80`-slot pinned
  ring -> `3 × 32` persistent GPU 0 cold-expert buffers in an `814 MiB` aliased workspace) that
  speculatively pre-stages cold experts during each layer's Attention span.

**Parity and 8K / 16K needle retrieval (2× RX 7900 XTX, `--expert-arena`, `auto` caches):**

- On `promptB.txt` (43 tokens <= 64), `--prefill-batch 2048` and `--prefill-batch 8` produced
  byte-for-bit identical final prompt logits and identical 48 generated tokens.
- On a 2,520-token diverse C++ prompt (`2048 + 472` chunks, crossing both the 512 SWA ring boundary
  and the 2,048 sparse indexer selection boundary), `--prefill-batch 2048` vs `--prefill-batch 8`
  measured **0.996335** final prompt logit cosine similarity with the same greedy top-1 token
  (`8493`) and reduced prefill wall time from **25.18 s** (100.1 tok/s) to **2.60 s** (968.8 tok/s).
- On an 8,192-token prompt with two passcodes planted near tokens ~400 and ~6,500 (`COBALT-7391-LYRA`,
  `482.75-THZ-ZETA`) and a 16,384-token prompt with three passcodes planted at tokens ~420, ~6,500,
  and ~13,200 (`VERMILLION-9042-ORION`, `PORT-55184-KILO`, `SHA-8813-VANGUARD`), batched prefill +
  GPU DFly2 `--spec-block auto` retrieved all passcodes verbatim (100.0% draft acceptance).

**Measured batched prefill & decode throughput (2× RX 7900 XTX, Ryzen 9 7950X, 16 threads):**

Measured on 2026-11-28/29 with `--gpu 0 --expert-arena --expert-cache auto --peer 1 --peer-cache auto --expert-profile build-hy4-exl3-peer/evidence/hy4-routes.txt`
(`178/215` slots on serial, `173/215` slots with `--draft`; pre-sized `sparse_cap` + SWA ring
`2,560`; prefill wall s includes workspace setup and `restore_tail` ms):

| Prompt tokens | Mode | Prefill wall (s) | Prefill tok/s (chunk tok/s) | `restore_tail` (ms) | Net decode tok/s | Free VRAM prefill -> decode (main / peer MiB) |
| ---: | --- | ---: | ---: | ---: | ---: | --- |
| 512 | Serial (`n=1`) | 1.320 | **387.9** (420.1) | 45.4 (5 ranks) | **25.6** | 580 / 1,702 -> 580 / 1,880 |
| 512 | GPU DFly2 `auto` | 1.174 | **436.2** (475.4) | 44.6 (5 ranks) | **47.6** | 698 / 1,702 -> 698 / 1,880 |
| 2,048 | GPU DFly2 `auto` | 1.670 | **1,226.3** (1,433.4) | 66.0 (8 ranks) | **56.9** | 698 / 1,680 -> 698 / 1,880 |
| 8,192 (PP8K) | Serial (`n=1`) | 6.325 | **1,295.2** (1,345.2) | 61.1 (8 ranks) | **29.0** | 580 / 1,680 -> 580 / 1,880 |
| 8,192 (PP8K) | GPU DFly2 `auto` | 6.378 | **1,284.4** (1,332.9) | 66.0 (8 ranks) | **54.8–74.5** | 698 / 1,680 -> 698 / 1,880 |
| 16,384 (PP16K) | Serial (`n=1`) | 12.455 | **1,315.5** (1,341.9) | 68.4 (8 ranks) | **27.3** | 574 / 1,680 -> 574 / 1,880 |
| 16,384 (PP16K) | GPU DFly2 `auto` | 12.832 | **1,276.8** (1,300.5) | 65.1 (8 ranks) | **51.6–65.3** | 692 / 1,680 -> 692 / 1,880 |

### Resident OpenAI / Anthropic / Web UI Server (`--serve`, `tools/serve_hy4.py`, `run-hy4-8085.sh`)

`strata-hy4 --serve` keeps the 52 GiB `Band-8` RAM arena, Main & Peer GPU expert caches, and GPU
DFly2 drafter resident across requests with exact prefix KV reuse (`RESUME`), per-chunk prefill
progress (`PP`), mid-generation `STOP` cancellation, greedy 55–75 tok/s GPU DFly2 speculative
decoding (`temperature=0`), and temperature/top-p/top-k sampling (`temperature>0`).

Launch on `127.0.0.1:8085` with all recommended performance flags:

```sh
./run-hy4-8085.sh                 # starts resident Web UI + OpenAI/Anthropic server on port 8085
./run-hy4-8085.sh --no-think      # default to direct answers (reasoning_effort=no_think)
./run-hy4-8085.sh --test          # run a streaming benchmark + live tok/s readout against port 8085
```
Never expose the server beyond `127.0.0.1` without `--api-key` (or `STRATA_API_KEY`).

**Optional rotated Q8_0 KV cache (HIP, GPU-resident EXL3):**

```sh
./run-hy4-peer.sh --model-dir /path/to/hy4-flash-exl3 --max-context 500000 --kv q8_0
```

FP16 remains the default. `--kv q8_0` applies a signed, orthonormal 32-point
Walsh–Hadamard transform to each block of the shared 512-channel MLA latent before
rounding it to INT8. The 64 RoPE channels stay FP16. Decode and the GPU DFly2
drafter rotate and quantize the latent query and use packed INT8 dot products;
softmax and value accumulation stay FP32. Batched prefill expands tiles in the
rotated basis for FP16 WMMA. Both paths rotate the accumulated value back before
the value projection. The sparse indexer's FP32 pool is separate.

The KV row layout takes 672 bytes instead of 1,152, including the block scales
and FP16 RoPE tail. This is a storage figure for the KV rows, separate from the
indexer, weights, and workspaces. At a 500,000-token capacity this saves about
2.72 GiB on GPU 0.

On two RX 7900 XTX cards with the 3.08 bpw pack, static caches of 96 main / 176
peer experts per layer and DFly2 block 4, decode went from 30.8 to 31.4 tok/s
after an 11-token prompt, and from 40.3 to 38.4 tok/s after a 4,096-token
prompt (192 generated tokens in each run, 500,000-token capacity). In a
separate check of 43 next-token positions across three short texts with the
same static caches, rotation reduced mean KL against FP16 from 0.0430 to
0.0341 nats compared with unrotated Q8_0. Sampled perplexity was 22.42 with
FP16, 23.85 with unrotated Q8_0, and 24.16 with rotation.

The 3.56 bpw EXL3 checkpoint can be used with the same launcher by changing
`--model-dir`. Its routed experts and indexer-query projection use genuine K3.5
tiles (56 words per tile). The routed expert arena uses Native tile order for
this rate, and needs about 60 GiB for the routed weights alone.

**With a static placement the emitted tokens are plain greedy decode's.** On the 43-token prompt
with 24 tokens generated, the uncached path at blocks 4 and 8 and the static caches 160/208 at
block 4 emitted serial decode's ids, counted the same routes per tier, and every one of the 23
serial logits rows was the same bits as the window row of the same token, position and context
(`evidence/spec_adapt/a2`, `a3`).

**With `--expert-adapt` they are not claimed to be.** The runner keeps the placement out of the
verify window:

- Nothing is published and nothing moves inside a window. The fills that landed are published when
  the round starts, and every row of the window is computed under that one placement.
- Every routed row is journaled with the tier that served it, the rejected drafts included. After
  the rollback, with nothing of the window in flight, the committed rows (the anchor and the
  accepted drafts) are fed to the placement as the layer calls they stand for: row by row, each
  row's MoE layers in decoder order, each call counting its routes, taking its decisions and
  publishing what landed. The rejected rows, and the final row of a full-cap win or of an accepted
  eos draft, are never fed. A discarded draft's routes reach no counter, no admission, no
  ownership and no decision.

What that does not give is the placement adaptive serial decode passes through. Two things differ,
measured on the two RX 7900 XTX cards with the 43-token prompt and 24 tokens generated:

- The rows of a window past its anchor are computed under the placement at the window's start,
  where serial decode has already moved the experts the anchor's row withdrew and admitted. With
  the profile's preload under the runtime placement, block 4 and every fill landed at each safe
  point (`HY4_ADAPT_SYNC=1`, below), the 24 emitted ids were serial decode's and every decision was
  too (191 replacements, the same digests), but 13 of the 23 logits rows were other bits
  (`evidence/spec_adapt/b2s`).
- A replay submits its layer calls' fills back to back, where serial decode's calls leave the
  device time to land them. The staging ring holds 16 records; when it is full a fill waits for a
  later call or takes the other device. From empty caches with 8 and 8 slots and every draft
  rejected, at blocks 2 and 8, the 24 emitted ids were serial decode's, but 30 and 96 of the 1,349
  decisions differed from serial decode's from the first replay that filled the ring, and 18 and 21
  of the 23 logits rows were other bits (`evidence/spec_adapt/b1`).

`HY4_ADAPT_SYNC=1` in the environment is a test hook for the second point: every safe point waits
for the fills in flight, so the placement is a function of the committed routes alone. With the
hook and every draft rejected at blocks 2 and 8 (1 and 7 discarded rows a round), serial decode and
the two speculative runs emitted the same ids, counted the same routes per tier, wrote
byte-identical `--adapt-log` files (1,349 decisions and the same digests) and gave the same bits for
all 23 logits rows (`evidence/spec_adapt/b1s`). `tools/hy4_spec_parity.py` holds a forced-rejection
run to that when the hook is set, and reports the differences without failing on them otherwise.

The rest ends as with a static placement, each checked in one run with 8 and 8 slots and block 4
(`evidence/spec_adapt/b3` to `b7`): an accepted eos draft ends the run by eos and its row is not
fed (1 window, 1 row fed, 3 not); a budget of 1 token runs no round and a budget of 3 ends after
one round by eos; `--verify-experts` read 656 resident slots back byte for byte with one owner per
expert and 1,066 fills published equal to 656 compulsory plus 410 replacements; the main GPU alone
ran 4 windows (11 rows fed, 5 not) with 328 compulsory fills and 332 replacements; and the wrapper
`tools/run_hy4.py` answered "4" through the same flags.

## CPU scalar reference

Without `--gpu` every dense product goes through the scalar CPU reference, which decodes the whole
matrix for each product: minutes a token. The runner refuses that until you pass `--exl3-cpu`. It
is the GPU-independent oracle behind `--verify-exl3`, not a way to generate at speed. On a CPU-only
build, `--gpu` is refused.

## Limits

- **The expert caches are opt-in.** Without them every routed expert runs on the CPU. Two test
  prompts then gave the same logits and token ids as the tree before the change.
- **No fast expert modes or fusion on a directory.** For a directory the runner refuses
  `--fast-experts`, `--fast-prefill`, `--split-host`, `--bundle-attn`, `--bundle-moe` and
  `--fused-ffn` as GGUF-path options.
- **BF16 sidecar drafter stays on the CPU.** `--draft` runs the EXL3 directory's DFly2 drafter in
  VRAM when the GPU-resident forward is active, and uses the CPU reference edition for a BF16
  sidecar file, `HY4_DFLY_CPU=1`, `HY4_SPEC_DUMP`, or `HY4_GPU_RESIDENT=0`.
- **With `--expert-adapt`, `--draft` does not reproduce adaptive serial decode.** A verify window
  sees one placement; the two differences are measured above. `--expert-adapt` was not tried with
  `--draft` on other prompts, with longer generations, or with the display card as the main GPU.
- **No vision.** The vision tower is not loaded, and an image is not an input.
- Only integer bitrates in the safetensors trellis order. A half-integer rate is refused.
- **Not measured with the caches:** `--expert-ram-mib` at the same time, the upload from a cold
  page cache, the display card as the main GPU, a GPU other than gfx1100, other prompts and long
  generations. On one peer card and one prompt the peer cache alone gave no gain.
- Greedy text, one sequence at a time, without the Strata HTTP server protocol. Prompts up to
  16,384 tokens (crossing both the 512-token SWA ring and 2,048-token sparse indexer boundaries)
  have been validated on two RX 7900 XTX cards; contexts beyond 16K up to the one-million-token
  limit have not been measured.

## Smoke timing

On one RX 7900 XTX and a Ryzen 9 7950X (16 threads), a warm 43-token prompt took 3.07 s to
prefill and 5.49 s for 47 decode steps (8.6 tok/s). A separate 96-token chat smoke took 16.79 s
for 95 decode steps (5.7 tok/s). These timings exclude model load and upload and are not a
throughput guarantee. Validation on this machine reached 203 prompt tokens; that prompt took
95.4 s to prefill.
