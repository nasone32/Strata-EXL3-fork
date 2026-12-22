# NemoChonk 95B: two-GPU defaults

December 22, 2026. NemoChonk Nano 95B-A7B Preview EXL3-INT8 3.25 bpw,
Ryzen 9 7950X, 96 GiB DDR5, two Radeon RX 7900 XTX 24 GiB (`gfx1100`),
Linux ROCm 7.14. Headless GPU 0, desktop on GPU 1. Bidirectional BAR1
P2P, Q8 KV, fixed MTP spec 2, four slots provisioned, one active request.

## Results

| Median tok/s | Dense6 control | Standard configuration | Change |
|---|---:|---:|---:|
| Prefill 16K | 2375.08 | 2535.63 | +6.76% |
| Lasagna | 137.67 | 144.37 | +4.87% |
| Bubble sort | 162.29 | 170.00 | +4.75% |

The standard configuration is the user reference. Both runs placed 216
experts per layer on GPU 0 and 296 on GPU 1, with 131072 resident tokens.
Median PP16K time dropped from 6898.3 to 6461.5 ms. The two changes were
tested together. Individual results are in [profile 17](17_nemochonk_two_gpu_profile.md).

An experimental run with K projections duplicated on GPU 1, 98304 resident
tokens and 224/288 placement measured 2472.16 / 144.37 / 170.31 tok/s.
The 0.18% code difference was within the spread of repeated runs. This
configuration also changes KV residency and placement, so the 2.50% lower
prefill rate cannot be attributed to duplication alone.

All three runs matched token IDs across corresponding trials including
warm-ups. Each recipe produced 2332 tokens (1196/2270 drafts accepted),
each code response 967 tokens (566/800). All four PP16K first tokens
matched across configurations. Each run logged 11 graph captures and
29420 launches.

## Reproduce the reference configuration

The public example accepts the following overrides. The example by itself
uses a shorter context, a larger prefill chunk and a larger display reserve.
The measured 640 MiB reserve on the display card depends on desktop use.

```bash
./examples/nemochonk-exl3-2gpu-peer.sh --model-dir /path/to/checkpoint \
  --engine-bin ./build-qwen-exl3-hip/strata --peer-reserve 640 --peer-p2p on \
  --max-context 500000 --kv-resident 131072 --parallel 4 --prefill 1024
```

The benchmark used the native engine protocol, excluding HTTP and queueing.
PP16K uses the first 16,384 Tekken IDs of `docs/DETAILS.md`, changing the
first ID on each request. One generated token is excluded. Decode uses
`give me a recipe for a good lasagna` and `write a c code for bubblesort`
as separate short chats with high reasoning, greedy sampling, no prefix
reuse, through EOS. Each entry is the median of three timed runs after
one warm-up. These rates do not measure decode at 500K or concurrent load.

## What changed

For a pair of `gfx1100` devices, the tiled GDP recurrence now assigns two
values per wave instead of four (192 workgroups instead of 96). During
fused graph decode the primary computes the shared expert before waiting
for the peer, then combines routed results. Native Dense6 is enabled in
both the reference and the same-binary control. To reproduce the control,
set `STRATA_M5_GDP_WAVE2=0` and `STRATA_M5_EP_SHARED_OVERLAP=0`.
