# NemoChonk 95B: two-GPU prefill and decode profile

December 22, 2026. NemoChonk Nano 95B-A7B Preview EXL3-INT8 3.25 bpw,
Ryzen 9 7950X, 96 GiB DDR5, two Radeon RX 7900 XTX 24 GiB (`gfx1100`),
Linux ROCm 7.14. GPU 0 headless, desktop on GPU 1. Native engine from the
Qwen3.8 HIP build, using the settings from `run-nemochonk.sh`: 500,000
context, 131,072 resident Q8 KV, 640 MiB reserve on each GPU, BAR1 P2P,
expert parallelism and fixed MTP spec 2. Four slots provisioned, one active
request at a time. No HTTP, queueing or concurrent throughput included.

## Uninstrumented comparison

Median of three trials per task after one warm-up per task. PP16K uses
the first 16,384 Tekken IDs of `docs/DETAILS.md` with the first ID changed
each time. One output token excluded. Decode uses separate short chats:
`give me a recipe for a good lasagna` and `write a c code for bubblesort`.
Greedy, high reasoning through EOS, zero prefix reuse. Native `DONE` times.

| Chunk | Primary / peer / RAM experts per layer | PP16K tok/s | Recipe tok/s | Code tok/s | Recipe / code ms per window |
|---:|---:|---:|---:|---:|---:|
| 1024 | 216 / 296 / 0 | 2408.49 | 129.83 | 152.61 | 15.81 / 15.80 |
| 4096 | 189 / 277 / 46 | 2302.16 | 119.81 | 140.62 | 17.13 / 17.15 |

Both settings returned identical token IDs across corresponding trials.
Recipe: 2,332 tokens, 1,196 of 2,270 drafts accepted. Code: 967 tokens,
566 of 800 accepted. Estimated windows = emitted tokens minus accepted
drafts. Similar window times explain why acceptance matters here.

At 4096 the engine needs a 3.09 GiB host expert payload and 997 cache
slots. This path disables HIP Graph replay (`mistral5_engine.cu`, EP cache
planner). Even at 99.5–99.8% reported cache hits and zero fallbacks,
timed code responses staged 1,324–1,560 MiB each. This comparison changes
workspace, placement, transfers and graph replay together. The earlier
[64K, one-slot experiment](13_prefill_dma.md) fit all weights at 4096.
The first PP16K request took 18.33 s at 1024 and 8.25 s at 4096;
the warm medians above exclude those startup effects.

A separate two-trial check with `--parallel 1` kept the 500K context and
1024 chunk. It placed 263 experts on GPU 0 and 249 on GPU 1. Rates were
2305.83 / 128.59 / 151.55 tok/s for PP16K / recipe / code. This also
changes KV allocation, so it only tests whether provisioning fewer slots
helps this workload. It did not improve these runs.

## Kernel trace

Separate `rocprofv3 --kernel-trace --output-format csv` process with the
1024 default, one PP16K request followed by one code response through EOS.
Dispatch start timestamps selected by host monotonic time: request through
`DONE` for prefill, first output token through `DONE` for decode. Percentages
are summed kernel durations divided by wall time in the corresponding
interval. GPUs overlap; do not add their columns. Traced rates were 2345
and 136.49 tok/s. In particular, profiling adds overhead to graph replay.

| PP16K, 7.03 s | GPU 0 | GPU 1 |
|---|---:|---:|
| Dense EXL3 `k_m5_exl3_wmma_direct` | 2111 ms (30.0%) | 15 ms |
| Routed experts `k_m5_wave_grouped` | 1245 ms (17.7%) | 1610 ms (22.9%) |
| GDP recurrence `k_m5_gdp_wave` | 895 ms (12.7%) | — |
| Attention `k_m5_attn_tile` | 408 ms (5.8%) | — |
| BAR1 `k_m5_ep_send_bf16` / peer `k_m5_ep_reduce` | 281 ms (4.0%) | 217 ms (3.1%) |
| BF16 WMMA projections | 266 ms (3.8%) | 2 ms |

| Code decode, 7.09 s | GPU 0 | GPU 1 |
|---|---:|---:|
| `k_m5_dense6_multi4` + `dense6` + `dense6_multi3` | 1773 ms (25.0%) | 74 ms |
| `k_m5_moe_grouped_mr4` | 720 ms (10.2%) | 906 ms (12.8%) |
| `k_m5_bf16_mmvf_dual` + `rows` | 548 ms (7.7%) | 18 ms |
| `k_m5_ep_wait` | 422 ms (5.9%) | 4186 ms (59.1%) |
| `k_int8_head_vec_t` | — | 542 ms (7.6%) |
| Wide RMS reads, fast + dual | 336 ms (4.7%) | — |

The peer waits for the primary's dense layers between expert blocks.
Its 59.1% wait share overlaps primary work. The exposed primary wait
is 37.55 µs on average over 11,228 joins (401 windows × 28 MoE blocks),
about 1.05 ms per traced window. This is an upper bound on the time
that moving independent work across that join could hide in this trace.
The head on GPU 1 includes 370 ms for 400 three-row target calls and
171 ms for 648 single-row draft calls. The largest single dense decode
shape is `k_m5_dense6_multi4<3,4>` at 902 ms across 12,800 calls.
It computes GDP Q, K, V and output gate projections together.

Intersecting the dispatch intervals showed 1.941 s of simultaneous
kernel execution during prefill. GPU 0 ran alone for 4.470 s; the peer
ran alone for 0.230 s. During decode, excluding `k_m5_ep_wait` on both
cards, only 0.658 s overlapped. Of the 422 ms spent in the primary wait,
333 ms coincided with a non-wait kernel on the peer. Neither GPU had a
recorded kernel in 389 ms of prefill and 474 ms of decode. Kernel-only
tracing cannot separate copies, host synchronization and dispatch overhead
in these gaps. It also cannot establish achieved memory bandwidth.

## Temporary probes, 1024 chunk and four slots

The probes were built outside the source tree from the same HIP compile
and link commands as the local engine, substituting only the Mistral5 HIP
object. No launcher or production binary was changed. The numbers below
use untraced runs. Changes are relative to the first 1024 control.

| Probe | PP16K tok/s | Recipe tok/s | Code tok/s |
|---|---:|---:|---:|
| Initial control | 2408.49 | 129.83 | 152.61 |
| Move the primary join after the shared expert | — | 134.44 (+3.55%) | 158.16 (+3.64%) |
| Ordinary loads in direct WMMA | 2407.29 (−0.05%) | — | — |
| Two GDP state rows per wave | 2475.67 (+2.79%) | — | — |
| Later control | 2375.87 | 128.03 | 151.01 |
| Combined GDP and shared-expert changes | 2475.93 (+2.80%) | 133.78 (+3.05%) | 157.42 (+3.15%) |

1. **Decode:** In `Mistral5Engine::run_moe`, the shared expert only
   needs local activations. Schedule both shared projections and the
   activation between them before `k_m5_ep_wait` in the fused EP replay.
   Wait before `k_m5_combine_rmsnorm`, then run the routed up projection
   and final wide write. The small-row BF16 projection writes `routed_out`
   without overwriting `partial`, which still holds shared W2 output.
   The peer still completes before the primary consumes remote results.
   The measured window times fell to 15.27 / 15.25 ms. All eight responses
   including warm-ups matched the initial control token for token with
   identical acceptance counts.
2. **Prefill:** In `forward_window`, replace the tiled recurrence launch
   `k_m5_gdp_wave<4>` with grid `(heads,4)` by `k_m5_gdp_wave<2>` with
   grid `(heads,8)`, keeping 128 threads. This doubles the independent
   workgroups from 96 to 192 and preserves sequence order within each
   state row. PP16K fell from 6802.6 to 6618.0 ms. The two prefill probes
   also contain the decode scheduling change; a 1024-row prefill never
   enters the fused small-row join. Only the first output ID was checked
   for each long prompt; this does not establish logit parity.
3. **Neutral result:** Replacing the six non-temporal trellis loads in
   `k_m5_exl3_wmma_direct` with ordinary loads yielded no useful gain.

The later control includes a 16.07 s PP16K outlier and a code trial with
552/783 accepted drafts. All final output IDs still matched. The medians
include these observations. The controls differed by 1.0–1.4%, so small
differences should be treated cautiously.

An additional kernel trace with the reordered join reduced mean GPU 0
`k_m5_ep_wait` duration from 37.55 to 6.98 µs per block. The second trace
started directly with code and had 403 windows versus 401. It ran at
130.91 tok/s under instrumentation, slower than the original traced run.
Use the untraced trials for throughput and the trace for attribution.

## Combined verification and remaining questions

The combined build kept the original 216/296 placement and 29,420 graph
launches across the full sequence. All eight complete responses matched
the initial control in output IDs and acceptance counts. All four PP16K
first tokens matched. Untraced PP16K took 6.617 s; recipe and code took
15.35 and 15.32 ms per estimated window. These gains apply to one active
request on this pair. Concurrent slots, long-context decode, other cards,
sampling and full logit parity remain untested.

A separate combined trace followed the original PP16K → code sequence.
With the same 11,228 joins, GPU 0 wait time fell from 421.6 to 67.4 ms
(37.55 to 6.00 µs per join). Across 512 GDP launches, kernel time fell
from 895.0 to 533.3 ms. This trace also caught an **8.83 s interval
without GPU 0 dispatches** between two `__amd_rocclr_fillBufferAligned`
kernels, 147 ms into the request. GPU 1 had a concurrent gap. The traced
prefill rate was only 1002 tok/s. The trace cannot identify the cause
or establish whether the earlier untraced outliers share that cause.

Priorities: keep the 1024 chunk for this configuration, validate the two
probes under concurrent load before deployment, and instrument host-side
request initialization and memory operations around the fill sequence
for tail latency. For sustained throughput, the largest remaining targets
are the direct WMMA projections in prefill and the bundled three-row GDP
projections in decode. Their time shares are costs, not predicted gains.
