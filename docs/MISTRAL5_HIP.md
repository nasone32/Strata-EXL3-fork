# NemoChonk Nano EXL3 on HIP

The wave32 HIP engine detects Turboderp 3.12 bpw (`mul1`) and the earlier
3.25 bpw (`mul24`) layout. Both include MTP. The server keeps past reasoning
by default (`--reasoning-preserve on`). The commands below use the native serial protocol.
`MODEL` should point to the directory containing `config.json` and the shards.

```sh
HIP_VISIBLE_DEVICES=0,1 build-qwen-exl3-hip/strata --serve --exl3 "$MODEL" \
  --draft mtp --kv q8_0 \
  --max-context 8192 --prefill 512 --reserve 2048 --spec 3 --peer-device 1
```

The [server launcher](../README.md#nemochonk) defaults to Q8, bundled MTP
and 65536 context. The native binary defaults to FP32, suffix and 16384
context. Explicit `--kv` and `--draft` override `STRATA_M5_KV_Q8` and
`STRATA_M5_MTP` in both paths.

For one GPU, remove `--peer-device 1` and set `HIP_VISIBLE_DEVICES=0`.
After `READY`, send `GEN 8 temperature=0 1,3,21424,4`. Wait for `DONE` before
sending `QUIT`. `STOP` cancels the current request.

## Turboderp 3.12 bpw

The official revision is `sc_3.12bpw`. For the experimental
[4.12 bpw revision](https://huggingface.co/turboderp/NemoChonk-Nano-95B-A7B-Preview-exl3/tree/sc_4.12bpw),
use `--revision sc_4.12bpw` and a separate directory for its seven shards.
The loader checks the quantization settings in `config.json` and the
compressed tile widths before allocating the expert cache. The 4.12 bpw
layout uses 4-bit experts, a 5-bit head, 6-bit dense layers and 8-bit
attention and latent projections. The index lists 52,671,846,934 bytes
of tensors. All seven headers were inspected; full inference and memory
requirements have not been verified. The 3.60 bpw revision is unsupported.

The HIP binary detects `nemochonk_text` inside `text_config`. Point the
launcher at the original six safetensors shards and their index:

```sh
./run-peer.sh --family mistral5 --model-dir "$MODEL" --gpu 0,1 \
  --peer-device 1 --peer-p2p auto --cpu off --draft mtp --spec 2 \
  --kv q8_0 --max-context 65536 --prefill 1024
```

This layout uses the `0x83DCD12D` mul1 codebook, tensor-core tile order,
6-bit embedding rings, 3-bit expert pairs and a 4-bit language head.
The loader maps layer names and splits packed convolutions in memory.
It expands the 7-bit latent projections and converts the FP16 router and
other small projections to BF16 at load time. No repacked files are needed.
Vision still requires a separate compatible GGUF projector.

On compatible wave32 devices the loader selects the mul1 kernels. Each
lane decodes eight adjacent weights in tensor-core order. Decode uses
FP32 accumulation for 3-bit experts, the 4-bit language head and 5/7-bit
dense projections. Prefill stages decoded FP16 tiles in shared memory
for WMMA. `STRATA_M5_MUL1_WAVE=0` selects scalar decode and disables
decode fusion. `STRATA_M5_FAST_PF=0` selects scalar prefill. CPU expert
execution remains unavailable on this checkpoint.

`tools/test_mistral5_mul1.hip` checks each decoded weight using identity
inputs. Its header gives a standalone build command. Use the headless
GPU with no inference server running.

For an experimental BF16 prefill comparison on Turboderp, build the
`tune_hipblaslt` target alongside `strata`, then run:

```sh
python3 tools/tune_hipblaslt.py --preset nemochonk --gpu 0 \
  --tuner-bin build-qwen-exl3-hip/tune_hipblaslt --out /tmp/nemo-lt.txt \
  --reps 7 --warmups 3
```

Set `STRATA_HIPBLASLT_TUNING=/tmp/nemo-lt.txt` and
`STRATA_HIPBLASLT_VERBOSE=1` for both runs. Compare `STRATA_M5_LT_BF16=0`
(native WMMA, default) with `STRATA_M5_LT_BF16=1` (GEMM on the main
stream for 256–2048 rows). Check the hipBLASLt launch and fallback
counts at exit. Missing or incompatible solutions can use hipBLASEx.
The tuner compares against hipBLASEx, so measure end-to-end prefill
separately. Decode and the compressed EXL3 projections stay native.

## Speed settings for NemoChonk

The following environment variables accept `0` or `1`:

* Default `1` in the engine (opt out with `0`):
  * `STRATA_M5_DENSE6_P8`: use eight split-K parts for selected projections
    with 3–8 rows. This changes FP32 reduction order.
  * `STRATA_M5_BATCH_DENSE`: groups GDP and DSA projections and fuses GDP
    output with the per-slot convolution in batch decode. Both require the
    Dense6 path.
  * `STRATA_M5_TILED_ATTN`: with Q8 KV and RDNA WMMA, compute all 16 heads
    over tiles of 64 selected keys. QK uses FP16 operands with FP32
    accumulation. Merge the softmax states in FP32. Scratch space is
    8.0625 MiB per device, independent of context length.
  * `STRATA_M5_FAST_INDEX`: use a 16-by-16 WMMA tile for Q8 prefill scores
    on supported devices, reuse keys across four index heads for decode,
    and parallelize radix selection. Equal scores favor earlier positions.
    FP16 scoring can change which keys are selected.
  * `STRATA_M5_COMPACT_DSA=1`: in tiled attention, store signed offsets
    for VRAM and host values, and write the peak and sum directly to the
    merge buffer. Process single-sequence query tiles from the causal
    tail first. Independent batch slots retain their input order.
  * `STRATA_M5_INDEX_APPEND=1`: fuse indexer LayerNorm, BF16 rounding,
    H64 and Q8 storage for two or more contiguous rows in the target
    and MTP. Keys remain per-cell. Set `0` for separate Q8 launches.
  * `STRATA_M5_WAVE_GROUPED`: in WMMA grouped MoE prefill, decode weights in
    waves without LDS barriers and fuse `w1` output H128 + clamped ReLU^2 +
    `w2` FP16 rotation directly into `xrot2_f16`.
  * `STRATA_M5_WAVE_GDP`: for `rows >= 32`, fuse Q/K L2 normalization into
    tiled 8-row GDP conv1d and run disjoint-row wave recurrence without
    workgroup barriers.
  * `STRATA_M5_GDP_WY=1` (off by default): for eligible wave prefill chunks of 512 rows
    or more, solve the six rank-one updates for two tokens together.
    The Gram matrix uses the old raw-Q buffer after convolution. The
    different FP32 reduction order can change greedy output. Set `0`
    for the original recurrence, including on long chunks.
  * `STRATA_M5_EP_REDUCE`: for `rows >= 32` with EP, send BF16-packed
    latents to the peer and reduce peer route outputs locally on GPU 1
    before returning `[rows, 768]` sums, overlapped with the shared expert
    on GPU 0.
  * `STRATA_M5_BATCH_HEAD`: project all continuing slots' MTP draft logits
    together in a single multi-row `linear_head` call before per-slot
    sampling.
  * `STRATA_M5_ADAPTIVE_CHUNKS=1`: when other batch slots are decoding,
    adaptively cap the prefill chunk to `512` or `256` rows using the
    measured per-row prefill cost against `STRATA_M5_DECODE_DEADLINE_MS`
    while keeping the full `--prefill` chunk when solo.
  * `STRATA_M5_DECODE_DEADLINE=1` (`STRATA_M5_DECODE_DEADLINE_MS=200`):
    track time since the last batch decode step across `BADM` boundaries
    and run a decode step before starting a new admission or prefill chunk
    when active decoders would otherwise exceed the deadline.
  * `STRATA_M5_MULTI_PREFILL=1` (off by default): advertise `INFO m5_pair=1`
    and pair two pending text `BGEN` prompts into one concatenated
    `forward_window` (sharing embedding, dense projections and
    `WAVE_GROUPED` MoE while running per-slot GDP/DSA/MTP mixers
    independently). Measured slower than serialized 1024-row prefill
    (`1156.9 ms` vs `1055.6 ms` on 2×1024 fresh prompts on 2× RX 7900 XTX),
    so it defaults to `0` (opt-in).
  * `STRATA_M5_HOT_KV=1`: when `--kv-resident` streams cold K/V from GTT,
    keep a per-slot, per-layer direct-mapped VRAM hot-page cache (`2048`
    pages, `k_m5_hot_fill`) populated from cold DSA keys and invalidated on
    slot reset/copy/restore. Set `0` to read all cold keys directly from GTT.

* Default `0` in the engine (opt in with `1`):
  * `STRATA_M5_MTP_ADAPT`: for native serial MTP, start at depth 2 and
    estimate tokens per millisecond from the accepted prefix and elapsed
    time. Reconsider the depth every eight verification windows and probe
    the maximum every 48. Both `--spec` and `STRATA_M5_MTP_DEPTH` cap the
    choice. The confidence gate takes precedence. Suffix matches and the
    multi-slot scheduler keep their existing windows. Timing can change
    the depth and the sampled sequence even with a fixed seed.

`--prefill` accepts `1..8192` or `auto` (512). Disjoint mixer/MoE workspace buffers are
region-aliased, unused peer buffers are trimmed, and when the hot-expert
LRU cache (`M5EXPERTCACHE`) is active with `--prefill-borrow` (default on),
GPU 0 reserves only 8-row decode scratch permanently and borrows prefill
scratch and `scores` from tail cache slots, restoring them before decode.

On one GPU `STRATA_M5_ARENA_SEARCH=1` (default) tries earlier block
boundaries until the non-expert tensors and descriptors of all spilled
blocks fit in VRAM. The planner budgets prefill scratch separately and
targets room for eight decode rows, or two banks of 512 experts for
chunks of at least 4096 with DMA overlap (one bank without it).
Each candidate gets a fresh slot budget. If
space runs out it retains a viable smaller plan. `STRATA_M5_ARENA_SEARCH=0`
limits the search to one extra MoE block. Explicit slot and block limits
remain available through `STRATA_M5_EXPERT_CACHE_SLOTS` and
`STRATA_M5_EXPERT_CACHE_MAX_BLOCKS`.

`STRATA_M5_PF_DMA=1` (default) overlaps RAM transfers with GPU work
for windows of at least 4096 rows on one GPU or with two-GPU EP overflow.
Each bank holds only the RAM experts of one layer. Full-VRAM EP skips
the transfer. Peer exchanges run before the corresponding bank refill.
It requires two available
banks after scratch borrowing, fully pinned contiguous expert records
and uniform geometry. `M5PF_DMA banks=2` reports eligibility. Smaller
windows, explicit `STRATA_M5_EXPERT_CACHE_COPY` settings and unsupported
layouts use the normal cache. For long prompts on a headless 7900 XTX
try `--prefill 4096`: [PP16k results and memory cost](../mistral_qwen_comparison/13_prefill_dma.md).

`--cpu auto` is the default. The worker count is half the logical CPU
count minus two, bounded to 1..14. At 12 or more workers, AVX-512BW
can take up to four experts and at most half the misses. AVX2 can take
up to two and at most one third of the misses. Smaller pools take one
expert when there are at least three misses. `--cpu on` keeps the same
caps and removes the ratio check.

`--cpu on --cpu-threads 14 --cpu-experts 2` assigns up to two distinct
single-use misses per MoE block and routing window to 14 CPU workers.
`--cpu-experts` accepts 1..80 and implies `--cpu on`; `--cpu-threads`
accepts 1..256. `--cpu off` disables CPU routing. The CPU pool requires
one GPU, a mapped RAM expert arena, active expert cache and the default
grouped MoE kernels. Full-VRAM, peer and prefill windows above eight rows
stay on GPU. Repeated experts and LRU hits stay on GPU as well.

Workers read the two native `mul24` projections directly from RAM, with
AVX-512BW or AVX2/FMA/F16C. Use `STRATA_EXL3_CPU_MAX_ISA=avx2` to cap
the ISA. While the GPU stages the other misses, the CPU computes the
selected routes and returns their 768-element vectors to the original
route positions before weighting. `M5EXPERTCACHE` includes `cpu=` per
request and `M5CPU` prints the process total on exit. Different reduction
orders can change greedy output.

`STRATA_M5_EP_ADAPT=1` applies only when `M5EP_CACHE` reports that experts
spill to RAM on two GPUs. It counts routes by block, skips experts already
cached on the primary, and swaps a frequently used RAM record with a cold
peer record. At most one block can exchange an expert per forward, with
at least 64 processed rows between attempts. Transfers are synchronous.
`STRATA_M5_EXPERT_CACHE_TRACE=1` logs each exchange as `M5EP_ADAPT`.
Set `STRATA_M5_EP_ADAPT=0` to keep the initial peer ownership fixed.

In `--serve` mode, multi-point GDP checkpoints (`STRATA_M5_PROMPT_CACHE`,
default `12` per slot; `STRATA_M5_PROMPT_CACHE_EVERY`, default `4096`) and
a host-RAM conversation/prefix cache (`STRATA_M5_CONV_CACHE_MIB`, auto up
to `8192` MiB; `STRATA_M5_CONV_CACHE_SLOTS`, default `16`) preserve prefix
state across both solo `GEN` and batched `BGEN` turns, including
cross-slot prefix sharing and rewinds before trailing `[THINK]`/`[/THINK]`
tokens (`STRATA_M5_CACHE_TRACE=1` logs cache hits and parks).

`STRATA_M5_CONV_REUSE=1` shares immutable host K/V segments of up to
16 MiB across successive snapshots. Only segments from the same
saved or restored generation and within the unchanged prefix are reused.
Rewinding a slot shortens that prefix. The final draft row is saved
separately because MTP replays it on continuation. Cache tracing reports
`kv_reused_bytes` and `copied_bytes`; set `STRATA_M5_CONV_REUSE=0` to
capture every row again.

### Sessions and parallel requests

For a single slot, pass `--slot-save-path DIR` to the server. The existing
`POST /slots/0?action=save` and `?action=restore` endpoints take a JSON
`filename`. Native `SAVE path` streams K/V and index rows from their
authoritative pools into the shared v1 writer. It includes the live GDP
state, image keys, the deepest earlier checkpoint and valid MTP state.
`RESTORE path` checks model and configuration fingerprints, bounds and
checksums before replacing the slot. Use trusted files from the same model
and configuration. A device failure during installation ends the process.
Disk sessions are unavailable with `--parallel 2..4`.

The RAM guard uses available physical memory and cgroup limits. The default
`--conversation-cache-min-free-mib 2560` applies to parking and session
transfers. `--memory-limit-mib` overrides `STRATA_MEMORY_LIMIT_MIB` for
an additional cap. `--session-min-free-mib 4096` reserves disk headroom.
`--session-save-reclaim` allows SAVE to discard unpinned parked entries
under pressure and enables the server's bounded retry for an unpublished
RAM refusal. These checks cannot reserve memory against other processes.

`BGENI` tracks image rows per slot. Each `img_keys` hex value corresponds
to one image run, in order. With no keys the engine hashes the embeddings.
OpenAI Chat Completions supports `logprobs` on `GEN`, `BGEN` and `BGENI`;
serial `GENI` is excluded. `READY batch_lp` signals `LP` before admission
`T` and `BLP` before each slot's `BT`. Probabilities use raw logits.
`INFO batch_bias=1` allows request-local `logit_bias`; `-100` excludes a
token. Bias uses the host sampling path, which disables speculative
verification for that batch step. Nonfinite logits or target Q8 errors
end the affected slot and invalidate cached conversations before reuse.
Other active decoders can finish.

These settings can change logits and generated text. For an A/B test,
use the same prompts, sampling parameters, GPU placement and cache format.
The standalone HIP test checks attention, index scores, wave grouped
WMMA projections and GDP conv/wave recurrence against CPU/reference
calculations, and compares parallel selection with a stable sort.

On two RX 7900 XTX cards (gfx1100, Ryzen 9 7950X, 3.25 bpw checkpoint),
the following rates are total tokens divided by total engine time in
`DONE` records. Each row uses three different excerpts of `docs/DETAILS.md`
and requests a technical essay, 192 output tokens each, after warm-up.
Both builds used EP, HIP graphs, Q8, 250000 allocated context, prefill 512,
temperature 0.6, top-k off, min-p 0.005 and the same seeds. The baseline
used fixed depth 3 before these changes. The last column uses the new
kernels with fixed depth 2. Sampling and acceptance varied across runs.

| Prompt tokens | Baseline prefill tok/s | New prefill tok/s (adaptive) | Baseline decode tok/s | Adaptive decode tok/s | Fixed 2 decode tok/s |
|---:|---:|---:|---:|---:|---:|
| 512 | 1698.0 | 1739.1 | 126.6 | 145.2 | 151.4 |
| 2048 | 1493.1 | 1726.5 | 97.5 | 122.0 | 124.3 |
| 8192 | 1234.6 | 1689.7 | 89.5 | 117.6 | 122.3 |

With `STRATA_M5_WAVE_GROUPED=1`, `STRATA_M5_WAVE_GDP=1`, `STRATA_M5_EP_REDUCE=1`,
`STRATA_M5_BATCH_HEAD=1` and `--prefill 2048` on the same 250k-context setup
(all experts in VRAM, `--spec 2`), measured prefill and decode on the three
prompts are:

| Prompt tokens | Prefill tok/s (`--prefill 2048`) | Decode tok/s (`--spec 2`) |
|---:|---:|---:|
| 512 | 2257.2 | 171.2 |
| 2048 | 2462.3 | 123.4 |
| 8192 | 2407.0 | 118.4 |

On the 4-slot concurrent batch benchmark (`512`-token prompts, 432 tokens
after admission), enabling `STRATA_M5_BATCH_HEAD=1` improved aggregate
throughput from 252.0 to 258.1 tok/s (1.714 s to 1.674 s; 194.9 to 198.5
tok/s on an earlier 448-token batch sweep). On the tight `--max-context 16384
--prefill 8192` `M5EXPERTCACHE` run (`--reserve 640 --peer-reserve 640`),
workspace aliasing and full prefill-scratch borrowing increased active decode
cache slots from 87 to 1,796 (94.5%–99.9% decode hit rate vs 50.5%–52.9%).

## What the switches change

* **Multi-row and prefetched MoE:** On `gfx1100` with the fast wave32 path,
  routed expert decode (`T=1`, including native MTP drafting) packs four
  output tiles per CTA on `w1` (`nj=256`) and preloads four K tiles in
  registers on both `w1` (`3 bpw`) and `w2` (`3.5 bpw`). Speculative
  verification (`2 <= T <= 8`) compacts active routes by expert ID in a
  single parallel CTA (`k_m5_moe_plan_small`) and shares decoded EXL3
  weights across `MR1`/`MR2`/`MR4` microkernels while keeping exact
  per-route FP32 sums and EP masking. Set `STRATA_M5_MOE_MR=0` to use the
  previous per-route wave32 kernels, or `STRATA_M5_MOE_MR=1` to force it.

* **Dense 6-bit projections:** On `gfx1100`, the wave32 path preloads
  four K tiles per lane at one row, two at 2–4 rows and one at 5–8 rows.
  It reads the original `mul24` bitstream and keeps the previous FP32
  accumulation order. Set `STRATA_M5_DENSE6=0` to compare with the previous
  wave32 kernels. `STRATA_M5_DENSE6=1` opts in on other wave32 architectures.
  `STRATA_M5_FAST_W32=0` disables both. Eligibility requires 96 words per
  tile and a multiple of 32 K tiles.

* **Expert parallelism:** Two-GPU execution requires expert parallelism
  and bidirectional peer access. `STRATA_M5_EP=0` is rejected when a peer
  device is configured.

  Startup verifies transfers in both directions and reports 4 KiB
  round-trip times for BAR1 and pinned host staging. `--peer-p2p auto`
  requires BAR1 to be at least 10% faster in both directions. EP has no
  host fallback, so a failed threshold stops startup. `--peer-p2p on`
  (the local launcher) still verifies transfers and reports timings,
  but accepts a slower link.

  The primary holds all target blocks, including the shared experts. It
  keeps as many routed expert IDs per layer as its budget allows. The peer
  owns the remaining IDs, the LM head and optional MTP. `M5EP` reports the
  split. Only descriptors are duplicated. `DONE ... vram=main+peer/total`
  counts actual target routes, including speculative rows.

  During decode and verification two HIP graphs exchange GPU doorbells.
  The primary sends the 768-element latent vectors and masked route IDs
  over BAR1. The peer writes directly to the original route slots while the
  primary runs the shared expert and its own routes. Both transfers use
  FP32 for activations; the primary combines in router order. Prefill uses
  the same placement with stream events and grouped kernels for large chunks.

* **Prefill:** direct WMMA runs by default on eligible RDNA3/4 devices.
  `STRATA_M5_FAST_PF=0` disables the dense, grouped and BF16 WMMA paths
  and the fast prefill GDP recurrence. FP16 rounding and a different
  summation order can change a greedy choice. Keep this setting fixed
  when testing speculation.
* **Drafts:** `--spec 0` disables drafting. A positive window uses suffix
  proposals by default. `STRATA_M5_MTP=1` selects native MTP for greedy
  generation. `STRATA_M5_MTP_DEPTH` defaults to 3; the effective depth is
  limited by `--spec`. MTP uses roughly 1.29 GiB of weights on the LM-head
  device. It keeps separate K/V and indexer caches. With the default FP32
  cache setting these use 2,560 bytes per context token; with
  `STRATA_M5_KV_Q8=1`, MTP uses the same normalized Hadamard Q8 groups as
  the target cache and uses 660 bytes per context token. Prefill pairs target
  state `p` with token `p+1`.
  After verification, the engine rewrites accepted rows with the target
  states. Causal bounds exclude rejected rows.
* **HIP Graph:** Capture for decode and verification windows of 1–8 rows
  is on by default when all execution devices are `gfx1100` and the options
  are compatible. Set `STRATA_M5_GRAPH=0` for ordinary launches or `1` to
  force capture. The first use of each shape pays for capture. `M5GRAPH` on
  stderr reports the device, target row count or draft step, node count
  and total launches. Target and draft variant 1 includes sparse scoring
  beyond 2,048 visible keys. The position is updated on device for each
  replay. New requests reuse the graphs after resetting model state.

  Each GPU runs its own graph. Stream events order the peer copy.
  Native MTP feeds the verification
  window without a CPU wait between steps. The host checks a completion
  event at the end of the window before reading tokens or logprobs. The
  greedy head is captured separately. Sampled requests use the same
  target graphs and dispatch their own sampler. Prefill, state rollback
  and accepted-row cache updates stay outside capture.

  Graph mode supports FP32 and Q8 target caches. The host-managed expert
  cache, forced routing, block profiling, tensor dumps and
  `STRATA_M5_ROW_INVARIANT=0` automatically select ordinary launches.
  Forcing `STRATA_M5_GRAPH=1` with those options fails at startup.
* **Target cache:** `STRATA_M5_KV_Q8=1` selects Hadamard rotation and
  symmetric INT8 storage for the eight DSA layers. Each 64 values use
  64 codes and one FP16 scale. The target cache allocation drops from
  20,480 to 5,280 bytes per token (160 to 41.25 MiB at 8,192 tokens) for
  the eight target DSA layers. If native MTP is enabled, its separate cache
  adds 20 MiB at 8,192 tokens in FP32 or 5.16 MiB with Q8. These sizes
  exclude weights, workspaces and GDP state. The default target and MTP
  caches are FP32. Neither representation establishes checkpoint
  FP8 parity. Q8 cannot be combined with the first-layer FP8 experiments.

## Multi-row and prefetched MoE measurements

Two RX 7900 XTX (`gfx1100`), same Nano 3.25 bpw binary with HIP Graph and
Dense6 enabled, `--max-context 8192 --prefill 512 --reserve 2048
--peer-device 1`. Each cell shows `STRATA_M5_MOE_MR=0` → `1` in tok/s,
averaged over two warm greedy runs of 128 generated tokens (prefill excluded).

| Placement and decode | Essay | Repetitive |
|---|---:|---:|
| Layer split, FP32, `--spec 0` | 51.78 → 53.72 | 51.82 → 53.74 |
| Layer split, Q8, native MTP `--spec 3` | 69.70 → 82.65 | 122.59 → 141.09 |
| EP, FP32, `--spec 0` | 70.86 → 73.90 | 70.64 → 73.71 |
| EP, Q8, native MTP `--spec 3` | 89.72 → 99.45 | 156.58 → 172.74 |
| EP, Q8, suffix `--spec 7` | 68.80 → 71.97 | 206.25 → 238.29 |

On one RX 7900 XTX, FP32 `--spec 0` went from 10.02 to 10.52 tok/s on both
prompts (one 32-token run each). Token IDs, speculative acceptance and route
accounting matched across all six comparisons. The Dense6, EP and graph tables
below predate `STRATA_M5_MOE_MR`.

## Dense 6-bit decode measurements

Two RX 7900 XTX (`gfx1100`), same Nano 3.25 bpw binary with HIP Graph,
`--max-context 8192 --prefill 512 --reserve 2048 --peer-device 1`.
Each cell shows `STRATA_M5_DENSE6=0` → `1` in tok/s, averaged over two
warm greedy runs of 128 generated tokens. Prefill time is excluded.

| Placement and decode | Essay | Repetitive |
|---|---:|---:|
| Layer split, FP32, `--spec 0` | 46.44 → 51.84 | 46.44 → 51.83 |
| Layer split, Q8, native MTP `--spec 3` | 66.09 → 70.32 | 115.99 → 123.08 |
| EP, FP32, `--spec 0` | 62.93 → 70.93 | 62.73 → 70.69 |
| EP, Q8, native MTP `--spec 3` | 84.17 → 89.45 | 146.70 → 156.05 |
| EP, Q8, suffix `--spec 7` | 60.80 → 68.77 | 165.87 → 205.77 |

On one RX 7900 XTX, FP32 `--spec 0` went from 9.92 to 10.02 tok/s on
both prompts (one 32-token run each). Token IDs matched across all six
comparisons. With EP, the default and `STRATA_M5_DENSE6=0` also returned
identical `logprobs=4` records on both prompts for FP32 and Q8 + MTP
(20 tokens each). The placement and graph comparisons below predate Dense6.

## Expert parallel measurements

Two RX 7900 XTX cards, same HIP binary and checkpoint as below, HIP Graph
on for both runs. `--max-context 8192 --prefill 512 --reserve 2048
--peer-device 1`. Mean of two warm greedy runs per prompt, 128 generated
tokens per run, in tok/s. The layer split and EP produced the same token IDs.

| Target cache and drafter | Prompt | Layer split | EP |
|---|---|---:|---:|
| FP32, `--spec 0` | Essay | 46.51 | 62.87 |
| FP32, `--spec 0` | Repetitive | 46.54 | 62.71 |
| Q8, native MTP `--spec 3` | Essay | 66.40 | 84.26 |
| Q8, native MTP `--spec 3` | Repetitive | 116.46 | 146.74 |
| Q8, suffix `--spec 7` | Essay | 45.00 | 60.76 |
| Q8, suffix `--spec 7` | Repetitive | 123.73 | 165.58 |

Prefill was slower with EP. On a 2,042-token prompt (one run per setting),
FP32 prefill went from 2,467 to 1,729 tok/s, and Q8 with native MTP went
from 2,272 to 1,603 tok/s. For long prompts with short completions the
layer split can be faster overall.

## HIP Graph measurements

Two RX 7900 XTX cards, NemoChonk-Nano-95B-A7B EXL3-INT8 3.25 bpw,
`--max-context 8192 --prefill 512 --reserve 2048 --peer-device 1`.
Mean of two warm greedy runs per prompt with the same binary. Rates
use 128 emitted tokens divided by the `DONE` generation time in seconds.
They exclude prefill and first-use capture.

| Target cache and drafter | Prompt | Ordinary tok/s | Graph tok/s |
|---|---|---:|---:|
| FP32, `--spec 0` | Essay (44 tokens) | 42.58 | 46.42 |
| FP32, `--spec 0` | Repetitive (35 tokens) | 42.51 | 46.45 |
| Q8, native MTP `--spec 3` | Essay | 54.58 | 66.14 |
| Q8, native MTP `--spec 3` | Repetitive | 95.74 | 116.10 |

On one RX 7900 XTX with the same reserve and 32 generated tokens, essay
throughput rose from 9.84 to 9.92 tok/s (FP32, no drafts) and from 11.39
to 11.46 tok/s (Q8, native MTP). These single-run differences were under 1%.

## Checks

`tools/test_mistral5_kernels.hip` contains a standalone HIP build command.
It compares wave32 dense products (1–8 rows, both split-K widths) and
dense and grouped WMMA products with an independent CPU
bitstream decoder and checks Hadamard rotation and Q8 quantization.
For the two-GPU checkpoint tests:

```sh
STRATA_M5_REAL_TESTS=1 STRATA_MISTRAL5_MODEL="$MODEL" \
  python3 -m unittest -v \
    tools.test_mistral5_real.RealCheckpoint.test_hip_graph_replay \
    tools.test_mistral5_real.RealCheckpoint.test_graph_suffix_max_window \
    tools.test_mistral5_real.RealCheckpoint.test_native_mtp_greedy_replay \
    tools.test_mistral5_real.RealCheckpoint.test_native_mtp_stop_then_eos
```

For a runtime check of invariant 5, install `rocprofv3` from the matching
ROCm release and run:

```sh
STRATA_M5_REAL_TESTS=1 STRATA_M5_TRACE_GRAPH=1 STRATA_MISTRAL5_MODEL="$MODEL" \
  python3 -m unittest -v tools.test_mistral5_real.RealCheckpoint.test_hip_graph_runtime_calls
```

This traces one serial request with MTP, Q8 and logprobs. It checks the
HIP runtime calls from the first graph launch through the last result
event query. Loader, initial prefill and teardown are outside that interval.
Add `STRATA_M5_EP=1` to also record kernel timestamps and check that
expert matrix-vector products on the two GPUs overlap during replay.

On two cards with bidirectional P2P, compare tokens, logprobs, proposal
acceptance and route accounting to the contiguous split:

```sh
STRATA_M5_REAL_TESTS=1 STRATA_M5_TEST_EP=1 STRATA_MISTRAL5_MODEL="$MODEL" \
  python3 -m unittest -v tools.test_mistral5_real.RealCheckpoint.test_expert_parallel
```

Runtime checks were performed on RX 7900 XTX (`gfx1100`). For `gfx1201`
and `gfx1030` the checks cover compilation and register spills only.
