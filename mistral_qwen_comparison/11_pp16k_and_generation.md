# NemoChonk PP16k and EXL3 generation

Ryzen 9 7950X, 96 GiB RAM, two RX 7900 XTX 24 GiB (`gfx1100`).
Single-card tests use GPU 0 (03:00.0); GPU 1 (09:00.0) drives the display.
The benchmark runs the HIP engines sequentially through their native server
protocol. See [bench_launch.py](bench_launch.py).

## NemoChonk Nano 95B-A7B Preview EXL3-INT8 3.25 bpw

Each configuration used a fresh process, one warm-up and three timed
requests. The input was 16,384 Tekken tokens from `docs/DETAILS.md`,
changing the first ID each time. Every timed request reported zero prefix
reuse. Times are median engine prompt times; generation of one token and
model loading are excluded. Context 65,536, Q8, MTP `--spec 2`, one slot,
640 MiB reserve per card, `--peer-p2p on` on two cards.

| `--prefill` | 1 GPU (s) | 1 GPU (tok/s) | 2 GPUs (s) | 2 GPUs (tok/s) |
|---:|---:|---:|---:|---:|
| 512 | 22.686 | 722.2 | 7.958 | 2,058.9 |
| 1024 | 17.400 | **941.6** | 7.169 | 2,285.5 |
| 2048 | 57.059 | 287.1 | 6.970 | **2,350.5** |
| 4096 | 25.306 | 647.4 | 6.987 | 2,345.0 |

On one GPU the slowdown at 2048 repeated in all three trials (57.05–57.26 s).
The placement log shows 64 cache slots covering 8 of 14 spilled MoE blocks,
compared with 435 slots covering all 15 spilled blocks at 1024 and 362
covering all 15 at 4096. This is a placement change worth investigating;
the sweep does not isolate its effect. On two GPUs the 2048 and 4096
medians differ by 0.24% and their observed timing ranges overlap.

## Generation through EOS

The user prompts were `give me a recipe for a good lasagna` and
`write a c code for bubblesort`. Each model used its own tokenizer and
chat template with default reasoning (NemoChonk high, Qwen xhigh).
Sampling was greedy (`temperature=0`). All 114 timed responses ended
with a verified EOS, including the 72 individual batch responses. Counts
include reasoning and EOS. No response was cut at 256 tokens.

The tables give medians of three trials per prompt after one warm-up per
prompt. Time and rate are separate medians. Serial rates divide emitted
tokens by the engine's `DONE` decode time. Loading and prefill are excluded.
Tokenizers and answer lengths differ, so also compare seconds to finish.

| Model | GPUs | Lasagna tok/s | Seconds | Tokens | Bubble sort tok/s | Seconds | Tokens |
|---|---|---:|---:|---:|---:|---:|---:|
| NemoChonk 3.25 | 1, simulated 16 GiB | 18.71 | 124.63 | 2332 | 21.08 | 45.87 | 967 |
| NemoChonk 3.25 | 1 | 66.96 | 25.87 | 1732–3035 | 69.57 | 14.09 | 980 |
| NemoChonk 3.25 | 2 | 129.55 | 18.00 | 2332 | 152.48 | 6.34 | 967 |
| Qwen3.8 Flash Next 4.05 | 1 | 68.24 | 13.10 | 859–959 | 57.79 | 5.58 | 317–460 |
| Qwen3.8 Flash Next 4.05 | 2 | 102.59 | 8.18 | 838–971 | 105.09 | 3.02 | 317–460 |
| Qwen4 35B-A3B 4.5 | 1 | 141.47 | 9.94 | 1370–1488 | 172.94 | 3.64 | 623–634 |
| Qwen4 35B-A3B 4.5 | 2 | 141.38 | 11.23 | 1585–1589 | 173.04 | 3.55 | 615–632 |

### Two GPUs, `--parallel 4`

Each trial ran four copies of one prompt concurrently. Aggregate rate
counts all `BT` tokens after the fourth admission through the last `BDONE`,
divided by elapsed wall time. The interval includes the tail with fewer
active slots. Token ranges are per response, including admission tokens.

| Model | Lasagna tok/s | Seconds | Tokens/slot | Bubble sort tok/s | Seconds | Tokens/slot |
|---|---:|---:|---:|---:|---:|---:|
| NemoChonk 3.25 | 261.37 | 24.29 | 1088–1757 | 300.24 | 15.61 | 955–1247 |
| Qwen3.8 Flash Next 4.05 | 137.93 | 26.52 | 781–1006 | 104.41 | 16.27 | 317–464 |
| Qwen4 35B-A3B 4.5 | 313.87 | 22.24 | 1746 | 349.10 | 9.04 | 790 |

Repeated prompts can share expert work. In every timed Qwen4 batch,
all four token streams matched exactly. NemoChonk produced two distinct
streams per batch; Qwen3.8 produced one to four. These numbers may differ
from four unrelated requests. Qwen3.8 automatically selected 32768
resident KV rows in batch and full residency in serial.

### Settings and reproduction

Context 65536, `--kv q8_0`, automatic KV residency. The following are
launcher settings, with reserves in MiB:

| Model | Prefill | MTP `--spec` | Primary / peer reserve |
|---|---:|---:|---:|
| NemoChonk | 1024 | 2 | 640 / 640 |
| Qwen3.8 | 8192 | 4 | 640 / 1024 |
| Qwen4 | 8192 | 3 | 512 / 640 |

NemoChonk used `--peer-p2p on` on two GPUs. Qwen used automatic peer
selection and the launcher's default CPU tier and in-memory repacking
policy. Qwen3.8 used the external MTP runtime and Qwen4 its bundled MTP.
These are configured profiles; this run did not sweep drafter settings.

For the 16 GiB simulation, `--reserve 8832` adds 8192 MiB to the usual
640 MiB. The engine's GPU arena fell from 22.51 to 14.51 GiB, and the
host arena rose from 18.42 to 25.50 GiB. The expert cache covered 6/20
spilled blocks with 52 slots versus 15/15 with 435. The card retained
the bandwidth and compute capabilities of the RX 7900 XTX.

From the repository root, use a fresh output directory for a new run:

```sh
.venv/bin/python mistral_qwen_comparison/bench_launch.py \
  --models /path/to/models --mtp /path/to/mtp/rt --out /tmp/opencode/bench-new pp tg
```

Model subdirectory names are in `MODELS` in the script. It checks the
local NemoChonk service before starting each engine and sending requests.
