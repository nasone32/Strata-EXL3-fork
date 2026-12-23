# NemoChonk Nano, Turboderp EXL3 3.12 bpw

Ryzen 9 7950X, 96 GiB DDR5, two Radeon RX 7900 XTX 24 GiB (`gfx1100`),
Linux ROCm 7.14. GPU 0 is headless. Runs were serial, with the panel's
inference services stopped. The baseline is the local generic HIP loader
for this same checkpoint, before the mul1 kernels.

Single slot, `--max-context 500000 --kv-resident 0 --kv q8_0 --prefill 2048
--peer-device 1 --peer-p2p on --reserve 640 --peer-reserve-mib 640
--draft mtp --spec 2`. The CLI ran greedily through EOS with a limit of
8192 generated tokens. Timings exclude loading and include reasoning.
The configured capacity is not the measured prompt length.

The 952-token prompt was rendered with the Mistral 5 template at `high`:

```python
text = "Here is a table of inventory records:\n" + "".join(
    f"Item {i}: {i+20} units available.\n" for i in range(100)
) + "Compute the total for items 11, 25 and 71. Explain your arithmetic in three short sentences, and conclude with the total."
```

| Implementation | Prefill tok/s (runs 1, 2) | Decode tok/s (runs 1, 2) | MTP accepted/offered |
|---|---:|---:|---:|
| Generic HIP | 412.1, 415.1 | 32.1, 32.1 | 128/161 |
| Wave32 + WMMA, before fusing routed activation and rotation | 2605.5, 2598.8 | 164.1, 164.1 | 127/163 |
| Wave32 + WMMA, fused routed activation and rotation | 2646.1, 2621.6 | 164.7, 164.8 | 127/163 |

All three implementations returned 167 units in 209 generated tokens, EOS
included. The repeat runs and both fused runs had matching token sequences including reasoning
(`ac79cd05ccdb084e`, first 16 hex digits of SHA-256 over the UTF-8 Python
list representation of the token IDs).

The final binary also served four concurrent Chat Completions requests
with 500000 context per slot, 131072 resident rows, Q8 KV, MTP depth 2
and reasoning preservation enabled. Each prompt had 508 tokens. All four
answers were correct (140, 147, 154, 161), with `finish_reason=stop`.
This checks concurrency with short inputs; long-context performance and
vision were not measured. GPU tests ran on `gfx1100` only.

## BF16 prefill: native WMMA vs tuned hipBLASLt

Same two GPUs and CLI settings as above. GPU 0 alone calibrated hipBLASLt
100401 with three warmups and seven timed repetitions per candidate,
32 MiB workspace, and 16 BF16 cases. The four (N, K) pairs were
(128, 3072), (512, 3072), (768, 3072) and (3072, 768), each at 256,
512, 1024 and 2048 rows. Both paths loaded the same
[table](23_nemochonk-gfx1100-hipblaslt-100401.txt). Only the
experimental path (`STRATA_M5_LT_BF16=1`) dispatched eligible BF16
projections to GEMM. Timings include activation conversion and rounding.

On the 952-token prompt, native WMMA took 362.4 ms (2626.8 tok/s)
and hipBLASLt took 360.7 ms (2639.3 tok/s, 101 launches, no fallbacks).
Both produced the same 209 tokens through EOS. MTP acceptance differed
(127/163 vs 128/161), so the small decode difference (164.8 vs 165.6
tok/s) cannot be attributed to faster decode kernels.

The longer test changes `range(100)` to `range(900)` above. It uses
one slot for both chunk sizes to isolate the effect of chunk size.

| 8152-token prompt | Runs | Prefill tok/s | Decode tok/s | Tokens to EOS | MTP accepted/offered | Prefill + decode ms |
|---|---:|---:|---:|---:|---:|---:|
| 2048 WMMA | 2 | 2659.5 | 164.3 | 206 | 127/157 | 4319.1 |
| 2048 hipBLASLt | 2 | 2678.2 | 155.1 | 214 | 127/173 | 4423.6 |
| 1024 WMMA | 1 | 2539.8 | 160.2 | 217 | 132/169 | 4564.5 |
| 1024 hipBLASLt | 1 | 2583.4 | 154.1 | 211 | 125/171 | 4525.2 |

At 2048 the serial order was WMMA, Lt, Lt, WMMA; values are means.
At 1024 Lt ran first. Each Lt run recorded 404 launches at 2048 or
808 at 1024, with zero fallbacks. Prefill throughput improved 0.7% and
1.7% respectively. All answers were identical and correct, but reasoning
tokens and MTP acceptance changed. Decode used the same kernels throughout.
Time to EOS increased by 104.5 ms at 2048 and decreased by 39.3 ms at
1024. Keep WMMA as default given the mixed results on this prompt.

The standalone HIP test uses identity inputs and a scalar bit-by-bit ring
decoder. It checks wave32 projections exactly and WMMA outputs within
`1e-6` absolute error, including uneven expert group sizes (13 and 115).
It covers 3, 4, 5 and 7 bits per weight. The new decode reduction order
and FP16 prefill inputs can change token selection.
