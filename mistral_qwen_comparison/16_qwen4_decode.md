# Qwen4 35B-A3B: decode on one and two RX 7900 XTX cards

December 22, 2026. Ryzen 9 7950X, 96 GiB DDR5, Linux ROCm 7.14,
two RX 7900 XTX 24 GiB (`gfx1100`). GPU 0 is headless. Qwen4 EXL3
4.5 bpw, 65,536 context limit, Q8 KV, 8,192 prefill chunk, one slot.
MTP uses the bundled runtime with `--spec 3` (lookup can extend a window
to five tokens). DFlash2 uses the EXL3 4.00 bpw drafter with `--spec 6`.

The two prompts were `give me a recipe for a good lasagna` and
`write a c code for bubblesort`. Each fresh process ran four alternating
pairs, greedy, xhigh reasoning, without prompt reuse. Discard the first
pair. Report median output tokens divided by engine decode seconds,
including reasoning through EOS.

## Placement

With the earlier MTP settings, one card held all 10,240 experts during
decode by borrowing the prefill workspace. With two cards, GPU 0 held
224 experts per layer and GPU 1 the remaining 32. GPU 1 handled 14.2%
of the timed recipe routes and 4.8% of the code routes. Across all
180,120 layer visits including warm-up, 60,173 had no peer work. The
peer graph had zero fallbacks. Both configurations hit VRAM on 100%
of routes. CPU singleton service and changes to RAM uploads cannot
accelerate routes that already hit VRAM.

## Final automatic 50/50 placement

With `--peer-balance` omitted, both engines reported 128 primary and 128
peer experts per layer (5,120 on each card), active BAR1 P2P and zero
fallbacks. All 16 generations, including warm-ups, reached EOS.

| Draft | Recipe tok/s | Code tok/s | Recipe / code ms per window | Recipe / code peer route share |
|---|---:|---:|---:|---:|
| MTP | 153.79 | 194.76 | 12.22 / 13.23 | 52.6% / 29.6% |
| DFlash2 | 185.62 | 270.22 | 15.12 / 17.47 | 50.7% / 29.1% |

These are medians of three timed responses per task. The MTP responses
had 1,454–1,629 and 724 tokens; DFlash2 had 1,468 and 590. Differences
from the sweep include changes in acceptance and output length.

## Placement sweep

The initial sweep used extra primary reserve to vary placement. Its
results are specific to these prompts and the startup profile. The final
`--peer-balance auto` default tries 128/128 for both drafters on the tested
pair, leaving the requested reserves intact. The profile determines expert
identity within each share. Measurements below are from the earlier sweep.

| Draft | GPUs | Dense changes | Primary / peer experts per layer | Recipe tok/s | Code tok/s | Recipe / code ms per window |
|---|---:|---|---:|---:|---:|---:|
| MTP | 1 | off | 256 / 0 | 143.32 | 175.95 | 12.85 / 13.60 |
| MTP | 2 | off | 224 / 32 | 144.77 | 177.15 | 12.79 / 13.78 |
| MTP | 1 | on | 256 / 0 | 144.58 | 177.23 | 12.76 / 13.53 |
| MTP | 2 | on | 224 / 32 | 144.41 | 170.04 | 12.96 / 13.85 |
| MTP | 2 | on | 134 / 122 | 146.19 | 178.65 | 12.34 / 13.25 |
| DFlash2 | 1 | off | 256 / 0 | 167.19 | 236.52 | 17.08 / 19.70 |
| DFlash2 | 2 | off | 226 / 30 | 166.12 | 246.86 | 16.46 / 18.94 |
| DFlash2 | 1 | on | 256 / 0 | 172.47 | 245.89 | 16.56 / 18.95 |
| DFlash2 | 2 | on | 226 / 30 | 171.36 | 256.88 | 15.96 / 18.20 |
| DFlash2 | 2 | on | 135 / 121 | 188.82 | 267.47 | 15.18 / 17.25 |
| DFlash2 | 2 | on | 112 / 144 | 188.63 | 274.04 | 15.00 / 16.96 |

Primary reserve: 512 MiB except 6,656 MiB for 134/122 and 135/121,
and 8,192 MiB for 112/144. Estimated windows = tokens minus accepted
drafts. The MTP advantage over one card was small. With DFlash2 the
112/144 placement gave the lowest window times on both tasks. It sent
57.2% of recipe routes and 33.7% of code routes to GPU 1. This split
also crossed the engine's threshold for inline primary hits. The result
includes both effects, and the generations changed from 1,326/921 tokens
to 1,508/753. No mixed-card pair or parallel slot throughput was tested.

## Placement and fallback checks

Separate DFlash2 startup checks used the standard 512/1,700 MiB reserves
and one full bubble-sort response each. The ranked assignment is static
for this all-VRAM configuration. The peer handled 33.5% of routes with
the earlier 112/144 prototype, 13.6% with `--peer-balance 30` (179/77), and 28.7%
with `--peer-balance 50` (128/128). Each run hit VRAM on 100% of routes.
These are individual checks with different continuations.

A temporary test build simulated failure after the balanced peer upload.
The engine released the balanced allocation, rebuilt the original 226/30
placement and completed 921 tokens through EOS. The fallback path was
tested with an injected error; no physical VRAM exhaustion was required.

## Kernel measurements

On GPU 0, three processes per arm in on/off/off/on/on/off order.
The benchmark and parity tools use Qwen4 dimensions (embedding 2,048,
four streams, rank 256). `STRATA_Q8_SPLIT_SUM` spreads each two-row
reduction over four waves. `STRATA_GR_DOWN_CACHED` reads normalized
activations directly in the staged Wave32 down projection. Qwen4 uses
these paths at widths 3–6; Qwen3.8 keeps its 4–6 range.

| Median µs, off → on | T=3 | T=4 | T=5 | T=6 |
|---|---:|---:|---:|---:|
| GDN QKV | 39.7 → 36.0 | 34.4 → 31.0 | 32.2 → 29.2 | 32.0 → 28.7 |
| GDN gate | 18.8 → 17.5 | 18.7 → 17.0 | 18.9 → 16.7 | 19.2 → 16.8 |
| GDN/QSA output | 17.9 → 17.2 | 17.9 → 16.8 | 17.7 → 16.6 | 17.9 → 16.4 |
| Gated residual down | 17.0 → 13.0 | 19.8 → 15.0 | 22.7 → 15.8 | 25.6 → 17.6 |

`q8_gemv_bench --cols 3,4,5,6 --iters 180` rotates weight buffers.
`fused_gr_bench 220 3 6 36` used `STRATA_HC_SPLIT=2` and
`STRATA_BENCH_QMIXED=1`, fast 1, including a stamp kernel in down times.
The GDN QKV and QSA Q synthetic matrices have the same dimensions;
the difference between their timings illustrates run-order sensitivity.

The fused benchmark reported zero differences. The MMVQ exact test
passed, including Qwen4 QSA and GDN bundles at widths 2–8, and
`gr_multi_parity` passed all 32 cases. The engine's staged Wave32
startup check also passed. All eight DFlash2 generations on two devices
with the original placement had identical output IDs between kernels
off and on. Changing placement can change rounding, draft acceptance
and continuation length.

## Reproduction

Use the Qwen4 HIP build with `STRATA_QWEN4_35B=ON`. Run with the
NemoChonk service inactive. Cases encode drafter, card count, dense
kernels, primary reserve in MiB, inline hit setting and optional placement
override. The two-card MTP peer reserve is 640 MiB and the DFlash2 one
is 1,700 MiB, as in the respective local tests.

```sh
.venv/bin/python mistral_qwen_comparison/bench_q4_decode.py \
    --model "$MODEL" --df2 "$DF2" --out "$OUT" \
    mtp-1-off-512-auto mtp-2-off-512-auto-off \
    df2-1-off-512-auto df2-2-off-512-auto-off \
    mtp-1-auto-512-auto mtp-2-auto-512-auto \
    df2-1-auto-512-auto df2-2-auto-512-auto
```

On the tested pair, verify the default without passing `--peer-balance`:

```sh
.venv/bin/python mistral_qwen_comparison/bench_q4_decode.py \
    --model "$MODEL" --df2 "$DF2" --out "$OUT/equal" --check-equal \
    mtp-2-auto-512-auto df2-2-auto-512-auto
```
