# Qwen3.8 decode: primary miss transfers and dense kernels

December 21, 2026. Ryzen 9 7950X, 96 GiB DDR5, two Radeon RX 7900 XTX
24 GiB (`gfx1100`), Linux ROCm 7.14. Qwen3.8 NEXT EXL3 4.05 bpw,
DFlash2 spec 6, Q8 KV, 250,000 context limit, 65,536 resident, prefill
8192, one slot, reserves 640/1700 MiB. Short prompts, greedy with xhigh
reasoning, complete output through EOS, no prompt reuse. The peer update
interval and replacement cap remained at 2 windows and 32 swaps.

## Same-build comparison without profiling

Four fresh processes: on, off, off, on. Each ran the two prompts alternately
four times. Discard the first pair from each process. Each cell below is
the median of six observations. Rate uses output tokens / engine decode
seconds. Window count is estimated as tokens minus accepted draft tokens.

| Prompt | Off tok/s | On tok/s | Change | Off → on ms/window | Off → on tokens/window |
|---|---:|---:|---:|---:|---:|
| give me a recipe for a good lasagna | 115.66 | 124.86 | +8.0% | 29.71 → 28.43 | 3.43 → 3.53 |
| write a c code for bubblesort | 109.00 | 118.85 | +9.0% | 46.38 → 42.02 | 5.11 → 5.07 |

Outputs varied: 943–1,095 vs 816–957 tokens for the recipe, 317–460 vs
317–464 for code. Three code responses on each side shared the same 317
IDs; those medians were 108.84 vs 120.37 tok/s. All four processes logged
zero peer fallbacks. These measurements include changes in acceptance,
placement and history. No single-GPU, Qwen4, long-input, parallel or sampled
throughput result is implied.

## Changes and attribution

* `STRATA_EXL3_P2P_ORDERED_DMA`: submit pinned contiguous RAM uploads on
  the miss computation stream. Stream order protects reuse without a
  separate staging hand-off. Mixed waves still use the staging stream;
  the per-slot reader events remain available for those waves.
* `STRATA_EXL3_P2P_PROTECT_PROMOS`: when scratch wraps, prefer overwriting
  entries whose score cannot beat the cheapest eligible victim. The next
  refresh still validates generation, ownership, activity and victim score.
  This uses the existing scratch allocation. Combined D2D promotions per
  1,000 layer visits rose from 153 to 194 across the four processes,
  including warm-up. Scratch protection can change expert placement.
* `STRATA_Q8_SPLIT_SUM`: distribute two-row Q8_0 reductions at widths 4–6
  across the four waves, retaining each sum's original order. Includes
  bundled projections. Explicit TSUM, single-row and non-temporal head
  paths keep their dispatch.
* `STRATA_GR_DOWN_CACHED`: use direct cached activation loads for exact
  widths 4–6 on the staged wave32 path. Each wave computes its own row
  without the shared tile and block barriers. The startup check still
  compares the result to the plain read.

Exploratory runs with `STRATA_EXL3_PROF=1`, one process per row, three
timed pairs after warm-up. These medians are noisy; in particular, ordered
DMA alone was neutral on the recipe. No individual gains should be added.

| Enabled | Recipe tok/s | Code tok/s |
|---|---:|---:|
| Control | 118.59 | 113.07 |
| Ordered DMA | 118.23 | 113.91 |
| Both dense kernels | 125.65 | 116.87 |
| Dense + scratch protection | 123.57 | 119.48 |
| All four | 125.48 | 119.71 |

On GPU 0 alone, medians of three benchmark processes per setting:
`q8_gemv_bench --cols 4,5,6 --iters 180` at six columns measured GDN QKV
46.4 → 41.3 µs, gate 34.7 → 32.8 µs, output 25.5 → 23.9 µs. At four
columns the QSA query regressed 51.8 → 53.3 µs. With `STRATA_HC_SPLIT=2`
and `STRATA_BENCH_QMIXED=1`, `fused_gr_bench 220 4 6 24` (fast 1)
measured down 25.3 → 18.2, 29.1 → 19.1 and 32.8 → 20.6 µs for widths
4, 5 and 6 respectively, including the stamp kernel.

## Validation and limits

HIP `strata` built for Qwen3.8 and Qwen4 on `gfx1100`. `exl3_flags_test`,
`mmvq_multi_parity` (exact mode including bundled projections) and
`gr_multi_parity` passed. For standalone tests explicitly set the kernel
switches to 1 and `STRATA_HC_SPLIT=2` because they bypass engine defaults.

Full-engine bitwise parity remains unverified. A separate CLI replay with
the same 317-token continuation as `--spec-follow` and `--spec-oracle`,
84 primary slots per layer, 9,000 peer slots and adaptation disabled gave
55 windows. The on/off argmax lists matched in 54/55 windows; two off
runs matched in 46/55. Residual hashes differed throughout even between
the off runs. All three reported one of 316 forced emissions differing
from argmax. The source of this variability remains unresolved.

## Reproduce

Use the [profile helper](14_qwen38_decode_profile.md#reproduce-the-engine-measurements)
and a fresh output directory. With the `bench` shell function from that
section and the four switches unset:

```sh
bench on1
(
  export STRATA_Q8_SPLIT_SUM=0 STRATA_GR_DOWN_CACHED=0
  export STRATA_EXL3_P2P_ORDERED_DMA=0 STRATA_EXL3_P2P_PROTECT_PROMOS=0
  bench off1
  bench off2
)
bench on2
```

## Follow-up: CPU singleton misses alongside BAR1 P2P

Same machine, prompts and EOS method. The four GPU optimizations above
stayed enabled on both sides. Four fresh processes ran off/on/on/off,
with six timed responses per prompt per setting. All 32 generations
including warm-ups stopped normally. Both GPUs retained the same capacity
(126 primary slots per layer, 9,093 peer experts), with zero peer fallbacks.

| Prompt | GPU only tok/s | CPU assist tok/s | Change | ms/window |
|---|---:|---:|---:|---:|
| Lasagna | 126.09 | 128.08 | +1.6% | 28.39 → 27.61 |
| Bubble sort | 121.61 | 144.12 | +18.5% | 42.44 → 35.55 |

The recipe difference is small relative to run variation. All six control
code outputs and three assisted outputs had identical 317-token sequences;
their medians were 121.61 and 146.18 tok/s. Other outputs varied. CPU and
GPU arithmetic can differ and full-model logit parity was not established.

The CPU took 123,118 rows across the two assisted processes including
warm-up. Direct expert uploads divided by inline layer visits fell from
1.93 to 0.98 (process counters). For layers with RAM misses, GPU 0 mirrors
FP16 inputs to mapped host memory before notifying the host. Eight CPU
threads run up to four single-use experts while the GPUs process their
rows. The CPU quota is also capped at half the pending uploads rounded up.
Scratch hits and likely promotions stay on GPU with the default protection
enabled. GPU 0 scatters the CPU results before signalling completion.
The host still waits for outstanding CPU work: a separate launcher check
reported 1,371.7 ms of host join time across 11,162 calls, which can overlap
GPU work. The measurements do not isolate the amount hidden.

Reproduce with the `bench` function above:

```sh
bench gpu1
bench cpu1 --cpu-singletons 4
bench cpu2 --cpu-singletons 4
bench gpu2
```

The standard local 250k launcher used this configuration. The Qwen3.8
two-GPU example now defaults to the same quota of four with AVX-512BW,
one slot, `--resident all` and BAR1 P2P. `--cpu off` restores GPU-only
execution. Only this dual-card workload was tested.
