# NemoChonk prefill: overlapping expert transfers

Ryzen 9 7950X, 96 GiB RAM, one headless Radeon RX 7900 XTX 24 GiB
(`gfx1100`). Same-day runs with 65536 context, Q8 KV, 640 MiB reserve,
one slot and MTP (`--spec 2` for NemoChonk, `4` for Qwen). Each model
encoded the same document with its own tokenizer and took the first
16,384 IDs. The text spans therefore differ. Median `DONE` prefill time
over three trials after one warm-up, changing the first ID each time;
zero prefix reuse, one output token excluded from timing.

| Model | Chunk | DMA off tok/s | DMA on tok/s | Change | Median time with overlap |
|---|---:|---:|---:|---:|---:|
| NemoChonk 3.25 bpw | 4096 | 1525.8 | 2048.1 | +34.2% | 8.000 s |
| NemoChonk 3.25 bpw | 8192 | 1675.3 | 2012.1 | +20.1% | 8.143 s |

Qwen3.8 Flash Next 4.05 bpw at 8192 reached **2280.1 tok/s** (7.186 s).
NemoChonk's best rate was 10.2% lower. Active parameter counts alone
do not measure the cost of moving experts or the attention workload.

The previous path waited for router IDs on the host and staged misses
on the compute stream. Large windows now transfer all 512 experts in
each spilled MoE block on a second stream. Two banks alternate; events
protect the GPU reader from early overwrites. This removes the per-block
router round trip. The A/B measures scheduling and placement together.
At 4096, 18 blocks instead of 17 spill to RAM and the planned host arena
grows from 20.88 to 22.11 GiB. At 8192 the corresponding figures are
19 to 20 blocks and 23.33 to 24.56 GiB. The extra bank comes from the
existing VRAM budget. This is a long-prompt result, not a decode test.

All timed NemoChonk trials returned ID 34341. With CPU experts and
drafting disabled, a separate 4096-chunk A/B gave byte-identical final
FP32 logits after an 8192-token prompt, a 69-token extension reusing
that prefix followed by decode, and a fresh four-token prompt plus decode.
The overlap path was not tested on a physical 16 GiB card or on RDNA4.

## Two GPUs with expert parallelism

Same host, two RX 7900 XTX 24 GiB cards, `--peer-p2p on`, reserves
640 MiB each, same PP16k protocol. With chunk 8192 the primary held
215 experts per layer and the peer 258. Only the remaining 39 needed
DMA. Of 1817 slots, scratch borrowed 1736, leaving 81 for two banks
of 39. The same build gave these three-run medians:

| Chunk | RAM experts per layer | DMA off | Default | Median time, default |
|---|---:|---:|---:|---:|
| 8192 | 39 | 2293.2 tok/s | 2383.2 tok/s (+3.9%) | 6.875 s |
| 4096 | 0 | — | 2397.2 tok/s | 6.835 s |

At 4096 all 512 experts fit across both GPUs (250 + 262), so there
is no RAM copy to overlap. The 8192 path exchanges peer ownership
before prefetch and tracks usage for subsequent exchanges. An A/B
with 256, 513, 16384 and 16453 prompt tokens reproduced all three
peer swaps and byte-identical captured final logits for each request,
including a 69-token extension followed by speculative decode.
To repeat the speed comparison, use `nemo-2-pp8192` with each of the
commands below, writing to fresh directories.

```sh
STRATA_M5_PF_DMA=0 .venv/bin/python mistral_qwen_comparison/bench_launch.py \
  --out /tmp/opencode/dma-off nemo-1-pp4096 nemo-1-pp8192
.venv/bin/python mistral_qwen_comparison/bench_launch.py \
  --out /tmp/opencode/dma-on nemo-1-pp4096 nemo-1-pp8192 q38-1-pp8192
```
