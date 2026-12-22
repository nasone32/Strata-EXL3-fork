# NemoChonk 95B: one RX 7900 XTX and system RAM

December 22, 2026. NemoChonk Nano 95B-A7B Preview EXL3-INT8 3.25 bpw,
Ryzen 9 7950X, 96 GiB DDR5, one headless Radeon RX 7900 XTX 24 GiB
(`gfx1100`, GPU 0), Linux ROCm 7.14. Only GPU 0 was visible to HIP.

## Results

| Median tok/s | One GPU, previous defaults | One GPU, new defaults | Change | Two GPUs, report 21 |
|---|---:|---:|---:|---:|
| Prefill 16K | 2056.66 | 2109.63 | +2.58% | 2535.63 |
| Lasagna | 93.27 | 97.75 | +4.80% | 144.37 |
| Bubble sort | 99.39 | 104.29 | +4.93% | 170.00 |

PP16K took 7.966 versus 7.766 seconds. The first output token matched in
all four paired trials. All 16 chat generations reached EOS. Bubble sort
matched across the single-GPU runs: 1019 tokens, 579/878 drafts accepted,
83.1% cache hits and 48.18 GiB of cumulative expert transfers per response.
Median code decode time fell from 10.252 to 9.771 seconds.

The recipe sequences differed. Timed outputs were 1880–1915 tokens by
the previous defaults and 1656–1691 with the new defaults. Cache hits were 89.8% and
90.0–90.1% respectively. The recipe comparison therefore measures throughput
on different generations. Neither chat reproduced the two-GPU token stream.
Both single-GPU runs reported zero expert-cache fallbacks.

## Configuration and protocol

```bash
./examples/nemochonk-exl3-1gpu.sh --model-dir /path/to/checkpoint \
  --engine-bin ./build-qwen-exl3-hip/strata
```

The public example sets a 65536-token context, 4096-token prompt chunks,
Q8 KV, 640 MiB reserve, automatic CPU assistance and bundled MTP spec 2.
One slot and one active request. The second run enabled native Dense6
and GDP wave2 together, now the gfx1100 defaults. To restore the control,
set `STRATA_M5_DENSE6_NATIVE=0` and `STRATA_M5_GDP_WAVE2=0`.
There is no peer synchronization to overlap on one GPU.

The single-GPU launcher allocated a 23.09 GiB registered host arena.
Eighteen MoE blocks used the expert cache (1,898 slots, 4,661.6 MiB).
The engine enabled two 512-expert prefill DMA banks and AVX-512BW CPU
assistance with 14 threads and up to four cold experts. Decode rates
therefore depend on CPU and memory performance as well as the GPU.

Same native protocol and prompts as [the two-GPU run](21_nemochonk_two_gpu_defaults.md).
Median of three timed trials per task after one warm-up, no prefix reuse.
PP16K uses 16,384 Tekken IDs from `docs/DETAILS.md` with a changing first
ID and excludes the one generated token. Decode uses independent short
chats (`give me a recipe for a good lasagna`, `write a c code for bubblesort`),
greedy with high reasoning through EOS. Times exclude HTTP and queueing.
The two-GPU reference uses 500K context, four slots provisioned, 1024-token
chunks and 131072 resident tokens. Comparing these configurations measures
the respective user setups rather than scaling at fixed memory settings.
