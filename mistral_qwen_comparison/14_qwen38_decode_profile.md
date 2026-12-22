# Qwen3.8 Flash Next EXL3: two-GPU decode profile

December 21, 2026. Ryzen 9 7950X, 96 GiB DDR5, two Radeon RX 7900 XTX
24 GiB (`gfx1100`, GPU 1 drives the display), Linux ROCm 7.14. Local
Qwen3.8 NEXT 4.05 bpw, compressed EXL3 DFlash2, one slot, Q8 KV,
250,000 context limit (65,536 resident), prefill 8192, reserves 640/1700 MiB.
These are short prompts, not measurements at 250k occupied context.

## What changed the rate

Native `--serve`, greedy (`temperature=0`, xhigh reasoning), no prompt
reuse, complete responses to EOS including reasoning. A and B are
`give me a recipe for a good lasagna` and `write a c code for bubblesort`.
Each row started a new process. Run AB four times, discard the first
pair and take the median of output tokens divided by engine decode seconds
for each task. The last row used AAAABBBB, discarding the first of each.

| Setting | A tok/s | B tok/s | A/B tokens per window | A/B ms per window |
|---|---:|---:|---:|---:|
| Spec 4 | 107.06 | 103.66 | 3.01 / 3.68 | 28.12 / 35.52 |
| **Spec 6, default peer adaptation (every 2, cap 32)** | **122.25** | **110.10** | 3.64 / 5.05 | 29.87 / 44.92 |
| Spec 8 | 118.92 | 111.19 | 3.82 / 6.22 | 31.83 / 56.01 |
| Spec 6, every window, cap 32 | 110.67 | 114.17 | 3.40 / 5.11 | 30.55 / 43.80 |
| Spec 6, every window, cap 64 | 115.65 | 121.21 | 3.60 / 5.20 | 31.00 / 42.88 |
| Spec 6, default, grouped | 123.93 | 148.46 | 3.61 / 5.20 | 28.99 / 35.22 |

Window counts estimated as generated minus accepted draft tokens.
Medians are independent. Greedy sequences varied between runs (baseline
927–962 and 319–460 tokens). With only three samples, the 1% coding
difference between spec 6 and 8 is inconclusive. Keep spec 6.

**Locality matters.** The four consecutive B requests hit VRAM on 83.9,
93.3, 95.8 and 96.5% of routes, at 90.29, 128.74, 148.46 and 151.46 tok/s.
The first timed alternating B and third consecutive B had identical 319
output IDs, at 108.54 vs 148.46 tok/s (89.4 vs 95.8% hits). The order
experiment demonstrates sensitivity to cache history. It is not a forecast
of a 37% improvement on arbitrary code. Updating every window with cap 64
helped B by 10.1% but cost A 5.4%. Peer refill traffic rose from 27,542
to 41,334 MiB across eight requests of varying lengths.

## Where time goes

The primary had 6,048 slots and the peer 9,027 out of 24,576 experts.
The engine registered 56.72 GiB of host memory and used direct DMA.
BAR1 was active (28.1 µs RTT vs 64.9 µs host probe); zero peer fallbacks.
The baseline process reported 132,287 direct expert uploads (312,470 MiB)
and 24,724 of 67,440 layer visits with no miss. These are process totals.

In the final pair of a separate three-pair instrumented run:

| Per window (ms) | A | B |
|---|---:|---:|
| Decode | 32.04 | 47.53 |
| Verify | 29.22 | 44.72 |
| Draft | 2.81 | 2.77 |
| Commit/emit | 0.01 | 0.01 |
| GPU `router+plan+bell` | 7.20 | 7.39 |
| GPU `copy+combine` | 3.28 | 16.79 |

GPU rows are subdivisions, not additional costs. GPU stamps included
10 extra windows per request and changed execution overhead. One timed
A outlier reached 47.22 ms/window. In `src/core/verify.cpp` the interval
between stamps 18 and 24 includes `capture_join`, so `copy+combine`
includes waiting for expert results. The router interval also includes
inline expert work. Neither label measures a single kernel.

### Kernel trace cross-check

`rocprofv3 --kernel-trace --stats -f csv`, first A after load, spec 6.
Both profiler attempts reached EOS but ROCm reported `Memobj map does
not have ptr` and SIGABRT at shutdown. Only the kernel-only run exported
usable CSV before the timeout. Treat these numbers as diagnostic. Decode
was slower under tracing (81.91 tok/s). Selected kernels starting in the
last 12.3064 s before DONE using the monotonic host clock; the boundary
includes one more window than the generated-minus-accepted estimate.

GPU 0 recorded 14,160 joins, totaling 1,484.5 ms. Pair each publish with
its following join in dispatch order. A GPU 0 `postscale_grouped_p2p_signal_kernel`
ending between publish and join completion (+10 µs tolerance) marks a
probable miss serviced on the primary. These 9,938 visits accounted for
1,417.4 ms (95.5%) of join time, median 80.0 µs vs 1.72 µs elsewhere.
The GPU 1 signal had already finished for about 1,260 ms of that wait.
This implicates primary miss service, including staging and computation;
the trace cannot isolate DMA alone. GPU 1 spent 7.02 s waiting/planning
for incoming work, overlapping GPU 0. Adding both GPUs' times would
double count concurrent execution.

Other GPU 0 kernels by summed duration: `native_mmvq_multi_kernel`
2,016 ms, `gemv_grouped` 1,424 ms, `gr_down_w32_kernel` 775 ms and
`gr_up_fast_q32_kernel` 536 ms. These include different shapes and
overlapping queues. The trace provides no hardware bandwidth counters.

## Next experiments, in order

1. **Adapt to changes in expert demand.** In `src/kernels/exl3_peer_adapt.cpp`
   test a short burst of more frequent replacements when the miss rate
   rises, then return to the default with hysteresis. Track refill bytes,
   window p95 and throughput for both alternating and grouped requests.
2. **Reduce primary miss stalls.** Instrument `src/kernels/cuda/exl3_experts.cu`
   at scratch lookup, `stage_parallel`, upload completion, GEMV and signal.
   Count deferred promotions discarded when scratch generations wrap.
   Compare admission based on reuse with the current policy before spending
   VRAM on a larger scratch ring. Preserve ownership and event ordering.
3. **Target dense projections on warm workloads.** Split `native_mmvq.cu`
   and `fused_gr.cu` timings by shape and actual window width, then measure
   bandwidth and occupancy before changing tiling. Recheck logits on
   fixed inputs and full EOS throughput. Draft-only work has limited upside
   here: even halving 2.8 ms saves about 3–5% of the measured window.

## Reproduce the engine measurements

From the project root with the NemoChonk service inactive, model and
drafter paths set, and `build-qwen-exl3-hip/strata` built:

```sh
bench() {
  name=$1
  shift
  .venv/bin/python mistral_qwen_comparison/bench_q38_decode.py \
    --model "$MODEL" --df2 "$DF2" --out "$OUT/$name" "$@"
}
OUT=$(mktemp -d)
bench base
bench profile --profile
bench s8 --spec 8
bench s4 --spec 4
bench every64 --swaps 64
bench every32 --swaps 32
bench grouped --grouped
```

The helper writes raw token IDs and engine logs. It uses the same native
arguments as the local launcher with `--cpu off`. It does not invoke rocprofv3. No single-GPU,
MTP, sampling at temperature 1, parallel serving or long-input run was made.
