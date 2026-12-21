# NemoChonk: RAM expert placement and CPU routing

Ryzen 9 7950X, 96 GiB RAM, one headless Radeon RX 7900 XTX 24 GiB
(`gfx1100`). NemoChonk Nano 95B-A7B Preview EXL3-INT8 3.25 bpw,
65536 context, Q8, MTP depth 2, greedy, default reasoning. The 16 GiB
simulation uses `--reserve 8832` instead of `640`. GPU bandwidth and
compute are still those of a 7900 XTX.

## Placement

The original planner tried only one additional MoE block in RAM.
This could leave several spilled blocks outside the hot cache and
their non-expert tensors in RAM. The new planner searches earlier
boundaries and accounts for scratch borrowed from the LRU tail.

| VRAM / chunk | Split before → after | Covered MoE blocks | LRU slots |
|---|---|---|---|
| 16 GiB simulated / 1024 | 15 → 12 | 6/20 → 22/22 | 52 → 684 |
| 24 GiB / 1024 | 21 → 21 | 15/15 → 15/15 | 435 → 435 |
| 24 GiB / 2048 | 22 → 20 | 8/14 → 16/16 | 64 → 923 |
| 24 GiB / 4096 | 21 → 19 | 15/15 → 17/17 | 362 → 1386 |

At 16 GiB the GPU arena remained at 14.51 GiB. The host arena grew
from 25.50 to 27.02 GiB. The LRU now holds 1679.9 MiB. A slot takes
2,575,360 bytes. The cached route counters exclude uncached blocks;
comparing their staged bytes alone would miss the original direct
RAM traffic.

### Complete responses, GPU execution of all experts

One warm-up and three timed responses per prompt. Median decode rate
from `DONE`, including reasoning through verified EOS, no prefix reuse.
Baselines are from [the previous comparison](11_pp16k_and_generation.md).

| VRAM | Lasagna before → after (tok/s) | Bubble sort before → after (tok/s) |
|---|---:|---:|
| 16 GiB simulated | 18.71 → 57.70 | 21.08 → 56.78 |
| 24 GiB | 66.96 → 67.17 | 69.57 → 69.53 |

At 16 GiB the new runs emitted 2110 and 967 tokens respectively.
Median times were 36.57 and 17.03 seconds. Cache hit rates were
65.6% and 52.6%; no direct routes or cache fallbacks were recorded.
Greedy outputs can change across placements and repeated runs.

### PP16k

The same 16,384 Tekken IDs as in report 11, changing the first ID per
trial. One output token; one warm-up and three timed prefills.

| Chunk | Previous tok/s | New tok/s |
|---:|---:|---:|
| 512 | 722.2 | 720.5 |
| 1024 | 941.6 | 943.7 |
| 2048 | 287.1 | 1300.6 |
| 4096 | 647.4 | 1517.9 |

At 2048, the first revised plan delivered 1304.9 tok/s. Reserving
space for all 512 experts after scratch borrowing moved another block
to RAM and delivered 1276.3 tok/s. The final planner applies that
larger target from 4096 onward. The final 2048 and 4096 retests had
CPU routing enabled with the AVX2 cap and recorded zero CPU routes.

## Cold experts on CPU

The same full-response workload with the revised arena, 14 workers
and three timed runs per prompt. AVX2 was forced on the 7950X using
`STRATA_EXL3_CPU_MAX_ISA=avx2`; there was no AVX2-only machine.
Fixed limits count distinct single-use misses per block and window.
Automatic mode also limits CPU work according to the number of misses.

| VRAM | CPU setting | Lasagna tok/s | Bubble sort tok/s |
|---|---|---:|---:|
| 16 GiB simulated | Off | 57.70 | 56.78 |
| 16 GiB simulated | AVX2, fixed 1 | 59.09 | 60.66 |
| 16 GiB simulated | AVX2, auto (up to 2) | 61.08 | 60.77 |
| 16 GiB simulated | AVX-512BW, fixed 2 | 62.36 | 62.80 |
| 16 GiB simulated | AVX-512BW, fixed 3 | 65.72 | 65.18 |
| 16 GiB simulated | AVX-512BW, auto (up to 4) | 69.93 | 68.62 |
| 24 GiB | Off | 67.17 | 69.53 |
| 24 GiB | AVX-512BW, auto (up to 4) | 77.02 | 80.76 |

Single-trial tuning probes at simulated 16 GiB gave 65.73/68.43 tok/s
with four fixed AVX-512 experts and 59.83/66.27 with six. Auto leaves
at least one GPU miss per CPU job on AVX-512 with 12 or more workers.
On AVX2 it leaves at least two. No cache fallbacks were logged.

At 16 GiB, automatic AVX-512 produced 1179 and 967 tokens, taking
16.86 and 14.09 seconds. The median CPU route counts were 39,921 and
32,940. On bubble sort, with 967 tokens in both runs, the median
staged record count dropped from 104,453 to 70,593 (269.0 to 181.8 GB).
At 24 GiB the automatic runs produced 1728 and 1014 tokens in 22.44
and 12.56 seconds. Length differences affect completion time.

The CPU test compares both SIMD decoders with independent circular
bit extraction for 3 and 3.5 bpw. On a four-token checkpoint probe
with two forced cold experts, final decode logit cosine similarity to
GPU staging was 0.999597 for both ISAs (maximum absolute delta 0.325).
This is one numerical check; the benchmarks measure throughput and
do not establish model quality equivalence.

### Reproduction

Use a fresh directory per build and setting. The CPU sweep uses the
same prompts, EOS checks and output format as the GPU runs.

```sh
.venv/bin/python mistral_qwen_comparison/bench_launch.py --out /tmp/opencode/placement \
  --cpu-experts 0 nemo-1-tg16 nemo-1-tg nemo-1-pp512 nemo-1-pp1024 nemo-1-pp2048 nemo-1-pp4096
.venv/bin/python mistral_qwen_comparison/bench_m5_cold.py --out /tmp/opencode/cpu \
  auto bw:14:2 bw:14:3 avx2:14:1
.venv/bin/python mistral_qwen_comparison/bench_launch.py --out /tmp/opencode/avx2-auto \
  --cpu-isa avx2 nemo-1-tg16
.venv/bin/python mistral_qwen_comparison/bench_launch.py --out /tmp/opencode/auto24 nemo-1-tg
STRATA_M5_REAL_TESTS=1 STRATA_M5_COLD_TEST=1 .venv/bin/python -m unittest \
  tools.test_mistral5_real.RealCheckpoint.test_single_gpu_ram_experts
```
