# NemoChonk 95B: Dense6 weight decoding on RDNA3

December 22, 2026. Ryzen 9 7950X, 96 GiB DDR5, two Radeon RX 7900 XTX
24 GiB (`gfx1100`), Linux ROCm 7.14. Headless GPU 0 for isolated kernels.
NemoChonk Nano 95B-A7B Preview EXL3-INT8 3.25 bpw. Full-engine runs use
BAR1, Q8 KV, 500K context, four slots provisioned, one active, 1024 prompt
chunks, 640 MiB reserve per card and fixed MTP spec 2.

## Kernel change

The three-row Dense6 kernel reuses each group of eight decoded weights
for all three rows. Each state is masked to 16 bits. Multiplying by the
24-bit constant `0xDCD12D` needs only the low 32 result bits. The new
path uses `__umul24`, adds the -509 bias inside the byte sum, then shifts
the signed result by two. The gfx1100 assembly uses `v_mul_u32_u24` in
place of `v_pk_mul_lo_u16` plus `v_mad_u32_u16`. Load lookahead increases
from two to four tiles. Split-K partitions and FP32 accumulation order
stay fixed. No expanded weight cache is required. The isolated gfx1100
build (`hipcc -O3`) reports 89 versus 97 next-free VGPRs and zero private
segment bytes in both cases for the single-matrix kernel with 4 or 8 waves.

An isolated GPU check compared all 65,536 states against the original and
a CPU reference. Random FP32 inputs and packed tiles matched bitwise across
22 matrix cases with four or eight waves. The standalone kernel suite also
checks the three-row path against the independent bit-by-bit CPU decoder.

## End-to-end protocol

Compare the two paths within each placement. One warm-up and three timed
generations per chat, greedy high reasoning through EOS, zero prefix reuse.
Prompts: `give me a recipe for a good lasagna` and `write a c code for
bubblesort`. Rates are medians of native decode tok/s. The second placement
also splits GDP projections and overlaps shared-expert execution; comparisons
between placements do not isolate weight decoding.

| Placement | Task | Original | Native | Change |
|---|---|---:|---:|---:|
| 216/296, 131072 resident | Lasagna | 130.01 | 137.91 | +6.08% |
| 216/296, 131072 resident | Bubble sort | 152.98 | 162.50 | +6.22% |
| 224/288, 98304 resident, split GDP | Lasagna | 140.01 | 144.27 | +3.05% |
| 224/288, 98304 resident, split GDP | Bubble sort | 164.92 | 170.06 | +3.12% |

All 32 responses including warm-ups matched the reference token IDs. Each
pair also matched accepted and offered MTP counts. Recipe: 2,332 tokens,
1,196/2,270 drafts accepted. Code: 967 tokens, 566/800 accepted. The
combined gain over the original 216/296 configuration was 10.97% and
11.16% respectively. The timings measure the arithmetic and lookahead
changes together. No concurrent requests or long-context decode were
measured in this comparison.

The optimized three-row path defaults on for one or two gfx1100 GPUs
(see [single GPU measurements](22_nemochonk_single_gpu.md)).
`STRATA_M5_DENSE6_NATIVE=0` restores the previous implementation. The
standalone HIP suite passed on GPU 0, including rows 1–8 and both split-K
partitions. Other GPU architectures were not benchmarked.
