# NemoChonk 95B: borrowing expert VRAM on both GPUs

December 22, 2026. Nano 95B-A7B Preview EXL3-INT8 3.25 bpw on a Ryzen 9
7950X, 96 GiB DDR5 and two RX 7900 XTX 24 GiB (`gfx1100`, Linux, ROCm
7.14). GPU 0 headless, desktop on GPU 1. Same settings and tasks as
[profile 17](17_nemochonk_two_gpu_profile.md): 500K context, 131072
resident Q8 KV, 640 MiB reserve per card, four slots, BAR1 P2P, fixed
MTP spec 2. The GDP and shared-expert experiments are excluded.

## How it works

`--peer-prefill-borrow on` enables the experiment (`STRATA_M5_EP_BORROW=1`
in the native engine). `off` restores the previous planner. Static placement
with the full workspace takes priority. If that fails with a chunk above
1024, the planner looks for a static split with smaller permanent workspaces.
It still budgets full mailboxes, scores, KV and MTP. This requires uniform
expert sizes and enough pinned host memory. The ordinary overflow cache and
its adaptive policy are unchanged.

Each card retains a contiguous group of experts from every layer in pinned
RAM as well as VRAM. A large window uses their VRAM for scratch and two
alternating DMA buffers. It streams each layer's group before routing.
Consecutive large prefill windows share the workspace. Switching back to a
small window, finishing prefill or resuming batch decode restores both groups
to their original addresses. Decode graphs keep their original descriptors.
Short prompts within the permanent workspace avoid this transfer.

## Results

Native tok/s, median of three runs after one warm-up, one active slot.
PP16K uses a changed first ID for each 16,384-token input, with one output
token excluded. Decode uses independent short chats through EOS including
reasoning, greedy, no prefix reuse. The overflow measurement is from the
earlier same-day profile; the other three rows use the rebuilt engine.

| Chunk / path | GPU 0 / GPU 1 / RAM experts per layer at decode | PP16K | Lasagna | Bubble sort |
|---|---:|---:|---:|---:|
| 1024 static | 216 / 296 / 0 | 2359.55 | 128.41 | 151.25 |
| 4096 overflow | 189 / 277 / 46 | 2302.16 | 119.81 | 140.62 |
| 4096 borrow | 219 / 293 / 0 | 2308.48 | 129.23 | 151.82 |
| 8192 borrow | 219 / 293 / 0 | 2186.60 | 128.69 | 151.40 |

At 4096 the new path regained 7.9% in recipe and 8.0% in code versus
overflow. PP16K changed by only +0.3%. Relative to the fresh 1024 control,
decode medians were within 0.7%, but PP16K fell 2.2% and 7.3% at 4096
and 8192. Keep 1024 for this setup. One of the three 1024 code trials
fell to 58.65 tok/s (others 151.41 and 151.25); the median includes it.
The cause was not established.

| Chunk | Permanent rows | Borrowed experts/layer GPU 0 + GPU 1 | Extra pinned RAM | Graph captures / launches |
|---:|---:|---:|---:|---:|
| 4096 | 512 | 30 + 22 | 3.49 GiB | 11 / 29420 |
| 8192 | 256 | 65 + 47 | 7.52 GiB | 11 / 29420 |

Both borrowing runs matched all reference token IDs (four recipes of
2,332 tokens, four code responses of 967 tokens and four PP16K first
tokens per setting). Draft counts were 1196/2270 and 566/800 throughout
both borrowing runs. The fresh 1024 control also matched token IDs, with
some variation in draft counts (1196/2269 and 559/793 observed).

## Four-slot functional check

For each chunk, two serial requests followed by four concurrent requests
used the same 1,233-token prompt (repeated filler followed by a request for
a short C function adding two integers). All 18 reached EOS. All six serial
outputs matched exactly, 124 tokens each. The 4096 and 8192 batches matched
slot by slot, 124 tokens each. Three slots matched serial; the remaining
slot used a different reasoning sequence and multiline formatting. The
1024 control also varied across slots (127/124/124/124 tokens). All variants
returned the same C function apart from whitespace. This checks restoration
and graph reuse on one workload; it does not establish bitwise parity,
concurrent throughput or long-context stability.

## Reproduction

Use the two-GPU settings above with `--prefill 1024`, `4096` or `8192`
and `--peer-prefill-borrow on`. Check `M5EP` or `M5EP_BORROW` and
`M5GRAPH captures` in the engine log. The 1024 control bypasses borrowing.
For the overflow control use `--prefill 4096 --peer-prefill-borrow off`.
Check planner arithmetic without GPUs:

```sh
c++ -std=c++17 tools/test_mistral5_ep_borrow.cpp -o /tmp/test_ep_borrow
/tmp/test_ep_borrow
```
