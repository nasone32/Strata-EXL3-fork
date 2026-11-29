# Tencent Hy4 Flash (experimental, text only)

`strata-hy4` is the native Strata runner for the split `hy_v4_flash` Q4_K_M
GGUF. It runs gated MLA with sliding-window and compressed sparse attention,
iHC residual streams, Engram lookups, and all 16 selected routed experts per
MoE layer. It uses the original weights and tokenizer in the GGUF, without
requantization or pruning. The normal Qwen and MiMo binaries and launchers
are unchanged.

The runner also opens the Hy4 Flash **EXL3 checkpoint directory**: see
[HY4_FLASH_EXL3.md](HY4_FLASH_EXL3.md) for its expert placement options. The GGUF-specific
fusion flags below do not apply to EXL3.

## Build and run

Use Linux x86-64 with AVX2, FMA, F16C and OpenMP. For an RX 7900 XTX:

```sh
cmake -S . -B build-hy4-hip -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_HY4_ONLY=ON -DSTRATA_ENABLE_HIP=ON \
  -DCMAKE_HIP_ARCHITECTURES=gfx1100 \
  -DCMAKE_HIP_COMPILER=/opt/rocm/bin/amdclang++ -DCMAKE_PREFIX_PATH=/opt/rocm
cmake --build build-hy4-hip --target strata-hy4
```

If ROCm is installed in a versioned directory, point
`CMAKE_HIP_COMPILER_ROCM_ROOT` at it and add its `lib` directory to
`CMAKE_BUILD_RPATH` or `LD_LIBRARY_PATH`. For a CPU-only build, omit the HIP
options. The focused build needs no llama.cpp checkout. Use
`STRATA_ENABLE_HY4=ON` instead of `STRATA_HY4_ONLY=ON` to add the runner to a
normal Strata build.

Keep all three GGUF shards together. Use the first shard with the text wrapper
and a Python environment with `regex` and `jinja2` (Strata's usual `.venv`):

```sh
model=/path/to/Hy4-flash-Q4_K_M-00001-of-00003.gguf
HIP_VISIBLE_DEVICES=0 python tools/run_hy4.py "$model" \
  'What is 2+2? Answer briefly.' --reasoning-effort no_think \
  --engine build-hy4-hip/strata-hy4 --gpu 0 --generate 32
```

Choose the headless discrete GPU where possible. `--gpu` takes the ordinal
after visibility filtering. Omit it for CPU-only inference. To check the
shards and tensor shapes without loading GPU weights, run
`build-hy4-hip/strata-hy4 "$model" --check`.

## System-RAM arena and hot experts

`--warm-experts` faults **all** 77.8 GiB of routed weights into system RAM
before inference and checks actual page residency. It uses the original
file-backed mapping rather than making a second copy. Linux can reclaim the
pages under pressure, so initial residency is not a guarantee for the whole
session. The 33.2 GiB Engram table is separate; only the rows used are read.
Leave enough RAM for the OS and other applications. Use
`--require-warm-experts` instead of `--warm-experts` to stop if any routed
weight page is missing at the final startup check.

To cache hot experts, first record routes on text representative of your
workload. Then pass the resulting profile and per-MoE-layer cache sizes:

```sh
HIP_VISIBLE_DEVICES=0 python tools/run_hy4.py "$model" \
  'Write a Python prime sieve, then explain how mmap works.' \
  --engine build-hy4-hip/strata-hy4 --gpu 0 --warm-experts \
  --record-routes hy4-routes.txt --generate 128

HIP_VISIBLE_DEVICES=0,1 python tools/run_hy4.py "$model" \
  'What is 2+2? Answer briefly.' --reasoning-effort no_think \
  --engine build-hy4-hip/strata-hy4 --gpu 0 --warm-experts \
  --expert-profile hy4-routes.txt --expert-cache 48 --peer 1 --peer-cache 80
```

The main GPU receives the highest-frequency experts in each layer. The peer
receives the next-ranked set and executes its own projections; P2P is off.
Uncached routes stay on the CPU, and all 16 selected experts still execute.
The three projections use the original Q4_K blocks on each tier. The host
does the same SwiGLU and intermediate quantization for all tiers so moving
an expert doesn't change its quantizer. For main-only caching, omit both
peer flags. Slots are static for the request; there is no adaptive eviction.

One slot per MoE layer costs about 156 MiB of VRAM across the 41 layers.
The 48/80 example therefore adds about 7.3 GiB on main and 12.2 GiB on peer.
Each GPU retains a 2,048 MiB sizing reserve when uploading weights. This is
not a guaranteed VRAM floor for a desktop that changes its usage.

### Measured on two RX 7900 XTX cards

The headless `03:00.0` card held dense weights and the main cache; the
display stayed on the `09:00.0` peer. Each arm started with all 79,704 MiB
of routed weights reported resident in system RAM. The caches were ranked
from a separate mixed text/code calibration run. The test prompt was 42
tokens, followed by 23 timed decode steps (24 emitted token IDs).

| Expert placement | Prefill tok/s | Decode tok/s | Main / peer / CPU routes |
| --- | ---: | ---: | ---: |
| CPU arena only (HIP dense) | 7.42 | 7.08 | 0 / 0 / 42,640 |
| 48 main slots per layer | 9.85 | 8.85 | 17,772 / 0 / 24,868 |
| 48 main + 80 peer slots per layer | 11.64 | 10.46 | 17,772 / 10,172 / 14,696 |

All three arms emitted identical IDs and byte-identical final prompt logits.
Timings exclude uploads, warmup and model startup, and reflect one short
prompt; the fraction of routes served by each tier depends on the profile
and input. The local mixed profile is in `build-hy4-hip/hy4-mixed-routes.txt`.

### Batched prefill and grouped GPU experts

`--prefill-batch 8` (the default) processes prompt tokens in layer order
and shares dense projection weight reads across up to eight tokens.
The causal MLA cache is still written and read in token order. Use
`--prefill-batch 1` for the serial comparison. GPU Q8_0 dense weights use
Strata's packed codes/scales layout, at the same size as the original
GGUF blocks.

`--fast-prefill` uses Strata's grouped Q4_K/Q8_1 GPU kernels on the main
and peer caches for prompt tiles of two or more tokens. `--fast-experts`
also uses those kernels for decode. This keeps Hy4's routed SwiGLU clamp,
and runs the activation and intermediate quantization on the GPU, avoiding the gate/up round trip
through host RAM. CPU cache misses use Strata's multi-token Q4_K/Q8_K row
kernels, with all rows for an expert grouped together. The Q8_1 path can
change logits, routing decisions, and generated tokens; use the exact
Q8_K path without either fast flag if you need bitwise CPU/GPU parity.

On the same two RX 7900 XTX cards, a held-out 184-token Python performance
prompt followed by 47 timed decode steps measured:

| Main / peer slots | Expert arithmetic in prefill | Prefill tok/s | Decode tok/s |
| --- | --- | ---: | ---: |
| 48 / 80 | Q8_K | 12.66 | 7.53 |
| 48 / 80 | Grouped Q8_1 | 19.12 | 8.21 |
| 80 / 112 | Grouped Q8_1 | 20.94 | 9.55 |

All runs used 8-token prompt tiles, Q8_K for decode, and a fully warmed
expert arena. The 80/112 run sampled at least 4,249 MiB free on main and
5,238 MiB on the display peer. These are measurements, not limits, and
this is one prompt. Greedy text remained coherent but differed between
arithmetics. All prompt logits were finite, and the 80/112 fast run had
0.9955 cosine similarity to the 48/80 exact logits with the same top token.
`--fast-experts` did not consistently accelerate decode in
a separate comparison. Start with `--fast-prefill --expert-cache 80 --peer-cache 112`
on this machine; use 48/80 if more VRAM headroom is needed.

On the shorter 42-token test at 80/112, grouped prefill raised throughput
from 20.62 to 28.64 tok/s with decode effectively unchanged at 11.75 tok/s.
The exact path still matched the old serial logits and IDs byte for byte.
`--split-host` additionally splits CPU misses by output rows when there are
fewer misses than workers. It matched the un-split output exactly, but its
single-run decode improvement (11.75 to 12.09 tok/s) is not enough to make
it a default.

### Speculative decoding with the official DFly2 drafter

`--draft SIDECAR` opts into speculative decoding with Tencent's official
DFly2 sidecar (`model-00148-of-00148.safetensors`, 1,691,383,434 bytes; the
loader validates every tensor name, dtype and shape). `--spec-block N` sets
the block width including the anchor (2..8, default 4; the verify window is
one eval_batch tile). `--spec-threads N` overrides the drafter's OpenMP
threads. `--draft` requires the exact expert arithmetic and is rejected
together with `--fast-experts`/`--fast-prefill`, so verification always sees
the same numbers serial decode would; `--record-routes` stays meaningful:
window rows that are rejected are subtracted from the route counters, and a
recorded profile from a speculative run is byte-identical to a serial run's
(measured, including a 17-of-20-accepted run).

Each round gathers only the committed latent KV rows the drafter reads (the
anchor row's own sparse selection at layers 25/29/33/37/41), drafts
`spec-block - 1` tokens from the standalone CPU drafter, verifies one
`eval_batch` window with layer-major rollback taps, and commits the
target-greedy accepted prefix plus the bonus token with EOS and output-cap
handling. Emitted tokens always equal plain greedy decode: measured on a
184-token prompt (48 tokens) and a 31-token reasoning prompt (40 tokens) at
block 4 and block 8, the speculative ID streams were byte-identical to the
serial runs, and a synthetic (random-weight) sidecar forcing ~100% rejection
reproduced the serial stream exactly - the forced-rejection path taken to
extremes. The wall report gains a `cpu drafter` bucket under
`--profile-buckets`; `--dump-logits` still captures the anchor-row prompt
logits.

Measured on the two RX 7900 XTX cards at 80/112 slots with the exact
arithmetic (no fast flags), fully warmed arena, 16 threads:

| Arm | Accept | Rounds -> tokens | Drafter / verify / anchor ms per round | Decode tok/s |
| --- | ---: | ---: | ---: | ---: |
| Serial, 184-token prompt | - | - | - | 9.8 |
| `--draft` block 4, same | 24/71 (33.8%) | 24 -> 48 | 111 / 226 / 108 | 4.5 |
| Serial, 31-token reasoning | - | - | - | 11.7 |
| `--draft` block 4, same | 27/42 (64.3%) | 14 -> 40 | 111 / 218 / 95 | 6.7 |
| `--draft` block 8, same | 30/69 (43.5%) | 11 -> 40 | 152 / 369 / 79 | 6.1 |

The official drafter's acceptance is real (85% on one 24-token window, seven
perfect 3-of-3 rounds on the reasoning prompt), but this CPU reference
edition costs 111-152 ms per round, so the round trip (drafter + batched
verify + anchor eval, about 445 ms for 2-3.6 committed tokens) does not beat
the 86-102 ms serial step on this machine. No acceleration is claimed; the
machinery, arithmetic guarantees and state plumbing are the deliverable, and
a faster drafter backend (GPU port of the same block) is what would make it
pay. One integration subtlety is worth recording: the draft state must be
the last committed row's final-normed hidden and sparse selection (upstream
`_commit_state`'s source row), not the anchor's own row - with the wrong row
acceptance measured 0.7-3.6% instead of 34-64%.

### Wall bucket profiling and fused decode round trips

`--profile-buckets` prints non-overlapping wall buckets for prefill and
decode. GPU round trips time themselves inside the HIP layer (enqueue wall
versus stream-sync wall); CPU scopes subtract any GPU time that fell inside
them, so the buckets are disjoint slices of the phase wall clock and their
sum is the phase total. `--self-test-hip` checks the decode kernels on GPU 0
with synthetic weights, `--profile-buckets` also reports free VRAM after
setup.

Three opt-in flags then cut the number of dense GPU round trips per decode
step. All need `--gpu`. `--bundle-attn` computes the Q low-rank, KV and
attention-gate projections (which share one input) in a single H2D/launch/
D2H/sync round trip. `--fused-ffn` keeps the shared FFN on the device:
gate and up in one launch, then a clamped/unclamped SwiGLU and the Q8_0
activation quantizer as one kernel, then down reading the device-resident
codes - one H2D and one D2H for the whole chain. `--bundle-moe` merges the
MoE latent and router projections into one round trip and moves the F32
router rows onto the GPU, which changes their dot order (routing scores can
differ in the last bits, so greedy tokens can diverge); the other two flags
reproduce the unfused GPU path bit for bit, including the Q8_0 quantizer
thresholds.

Measured on the two RX 7900 XTX cards at 80/112 slots with `--fast-prefill`,
a fully warmed 79,704 MiB arena, 16 threads, a fixed 184-token prompt and
47 timed decode steps:

| Arm | Decode ms/step | Decode tok/s | Dense calls / step |
| --- | ---: | ---: | ---: |
| Previous binary | 96.9 | 10.3 | 518 |
| New binary, defaults | 88.4 - 88.6 | 11.3 | 518 |
| `--fused-ffn` | 89.5 (one run) | 11.2 | 434 |
| All three flags | 80.5 - 80.9 | 12.3 - 12.4 | 475 (350 syncs) |

The default and `--fused-ffn`/`--bundle-attn` arms emitted identical IDs and
byte-identical prompt logits. The all-flags arm kept the same top token and
a 0.9938 prompt-logit cosine; 18 of 48 greedy IDs matched before the router
drift compounded (max |logit delta| 1.38 at peak 25.3). `--fused-ffn` saved
84 dense calls per step, `--bundle-attn` 84, and the router move saved about
5 ms/step of host MoE time. A 31-token reasoning prompt measured 90.5 ms/step
on the previous binary and 81.6 ms/step with all three flags. The
`--bundle-moe` router upload adds about 246 MiB on the main GPU; after setup
the 80/112 + flags configuration sampled 4,128 MiB free on main and 6,908 MiB
on the display peer, above the 2,048 MiB upload reserve.

Where the remaining decode time goes (all three flags, 80.8 ms/step): dense
GPU round trips 41.8 ms (52%, of which 39.3 ms is the observed host-side API
submission and copy wall time, about 80 microseconds per round trip -
hipMemcpyAsync from pageable host memory can itself block on the host, so
this bucket is submission/copy wall time, not pure launch overhead and not
by itself proof the GPU is idle), host MoE critical path 22.3 ms (28%),
GPU expert sync wait 8.1 ms, CPU attention/indexer 5.3 ms. The next lever is
further shrinking the 350 remaining dense syncs per step - for example a
persistent decode kernel or graph capture - and moving host expert rows and
Engram table gathers onto the GPUs. 40-50 tok/s was not reached in this
pass; these numbers say the dispatch overhead, not GPU arithmetic, is what
to attack next.


## Performance and limits

The HIP path uploads 6,971 MiB of dense weights from this GGUF. With the
expert caches omitted, all routed experts remain on the CPU. An SSD helps
when pages aren't resident.

On a Ryzen 9 7950X and one RX 7900 XTX (16 CPU threads), a same-input smoke
with 37 prompt tokens and 23 timed decode steps measured:

| Path | Prefill tok/s | Decode tok/s |
| --- | ---: | ---: |
| CPU | 3.45 | 2.60 |
| HIP dense + CPU experts | 7.48 | 7.43 |

Final prompt logits were byte-identical and all 24 generated token IDs
matched. Timings exclude model mapping and GPU upload. This was one pair of
runs, CPU then HIP, with no forced page-cache reset; cold disk reads can
make it slower. A separate chat smoke with a different prompt reached
3.80 decode tok/s over 27 steps on the HIP path. These early comparisons
used serial prefill and are not long-prompt throughput results.

The runner exposes greedy single-sequence text generation. It does not
provide the Strata HTTP server protocol, multimodal inputs, or speculative
drafting. Real prompts beyond the 2,048-token sparse selection boundary
and the advertised one-million-token context have not been validated.
The [llama.cpp PR](https://github.com/ggml-org/llama.cpp/pull/32517) was a
source reference only; no llama.cpp executable was used to check parity.
