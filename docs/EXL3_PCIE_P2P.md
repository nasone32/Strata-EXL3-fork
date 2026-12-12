# Automatic PCIe BAR1 P2P for EXL3 Decode (`--peer-p2p off|auto|on`)

Both 2-GPU EXL3 engines (`strata` for Qwen3.8-Flash-Next and `strata-hy4` for Tencent
Hy4-Flash) support direct GPU-to-GPU expert activation and output transfers over PCIe
BAR1 using shader writes and coherent `hipDeviceMallocUncached` VRAM doorbells. Routing
metadata stays on the host, all routed experts (10 for Qwen, 16 for Hy4) are evaluated,
and batched prefill stays on asynchronous host DMA where bulk DMA throughput is higher.

## Default Automatic Startup Probe & CLI Controls

Direct P2P is **enabled automatically (`--peer-p2p auto`, alias `--enable-p2p`)** on
2-GPU peer launches:

```sh
# Default (--peer-p2p auto): probes BAR1 integrity + RTT at startup and enables P2P when faster
./examples/qwen-exl3-2gpu-peer.sh --model-dir /path/to/qwen-exl3 --mtp-dir /path/to/mtp/rt
./run-hy4-peer.sh --model-dir /path/to/hy4-flash-exl3 --kv q8_0

# Explicit CLI overrides (work on launchers and C++ binaries alike):
./examples/qwen-exl3-2gpu-peer.sh ... --peer-p2p off   # force host staging
./examples/qwen-exl3-2gpu-peer.sh ... --peer-p2p on    # force BAR1 P2P if hardware-capable
./examples/qwen-exl3-2gpu-peer.sh ... --enable-p2p     # alias for --peer-p2p auto
```

Legacy environment overrides (`STRATA_EXL3_PEER_P2P=0|auto|1` and `HY4_P2P=0|auto|1`)
are also honored when `--peer-p2p` is not passed on the command line.

At startup, the C++ engine runs a bounded (~3 ms) hardware probe before serving traffic:
1. Checks bidirectional peer access (`hipDeviceCanAccessPeer` + `hipDeviceEnablePeerAccess`)
   and coherent uncached VRAM allocation above the configured VRAM reserves.
2. Executes 48 back-to-back BAR1 ping-pong rounds (20–24 KiB activation push + 72–80 KiB
   FP16 expert return + uncached VRAM doorbells) with XOR sentinel verification and a
   hardware spin timeout, comparing `BAR1 RTT` against 24 host-staging round-trips.
3. Prints an unmistakable startup verdict:
   - `P2P active: BAR1 RTT 12.1 us vs host 54.3 us (GPU 0 <-> GPU 1, ...)`
   - `P2P disabled (fallback to host): <reason>`

If P2P is blocked by BIOS or Linux IOMMU translation and you want to unlock it, enable
**Above 4G Decoding / Resizable BAR** in BIOS and add `amd_iommu=pt` to the Linux kernel
command line. For Qwen, do not combine BAR1 P2P with legacy `STRATA_EXL3_PEER_DEVICE_OUT=1`
or `STRATA_EXL3_VERIFY_HITS=1`.

If the verdict is `P2P disabled (fallback to host): ... data mismatch` on a machine where
peer access, ReBAR and IOMMU passthrough are already in place, the probe itself was the
problem on gfx11 builds before the fix below: the ping/pong kernels read the peer-written
sentinels through a `const __restrict__` pointer at a wave-uniform address, the compiler
emitted scalar loads (`s_load_b32`), and a system-scope acquire on gfx11 does not invalidate
the scalar cache, so the next round could read the previous round's value. Both `strata` and
`strata-hy4` probe kernels now read those words with relaxed system-scope atomic loads, which
are always vector loads. `--peer-p2p on` does not bypass a failed integrity probe.

## First hardware measurements

Two RX 7900 XTX cards with ROCm 7.14, one on PCIe 4.0 x16 and the other behind a
PCIe 4.0 x4 chipset link. The transport microbenchmark measured about 10–14 µs
for a round trip at 24–80 KiB with shader writes and VRAM doorbells, versus
53–61 µs with blocking host staging. At 6–16 MiB, asynchronous host DMA instead
had higher throughput (about 5.25 versus 3.65 GB/s at 16 MiB). These are transport
measurements, not whole-model speedups.

Prototype A/B results, mean decode tok/s over two runs per workload with reasoning
disabled and 65,536 tokens of allocated context:

| Model / workload | Host | P2P | Change |
|---|---:|---:|---:|
| Qwen 4.05 bpw, CODE | 83.10 | 87.30 | +5.1% |
| Qwen 4.05 bpw, PROSE | 73.85 | 74.70 | +1.2% |
| Hy4 3.08 bpw, CODE | 36.65 | 42.70 | +16.5% |
| Hy4 3.08 bpw, PROSE | 35.90 | 39.90 | +11.1% |

Qwen used 124 primary slots/layer, 8,400 peer slots total and `--spec 4` with MTP.
Hy4 used 164 primary and 200 peer slots/layer, DFly2 auto block width, and
`HY4_ADAPT_SYNC=1`. For Hy4 a separate fixed-width-4 run with synchronous Expert
Adapt matched the emitted tokens on CODE and PROSE (+14.2% and +10.5%). The
auto-width numbers include changes in draft acceptance. Qwen's greedy output also
diverged in the reasoning-enabled comparison, so the timings are not an isolated
transport measurement or proof of arithmetic parity. Fresh Qwen prefill at 9,664
tokens was effectively unchanged (1,405 vs 1,404 tok/s).

A rerun after adding a system-scope fence for every P2P writer used the same
reasoning-disabled profiles:

| Model / workload | Host tok/s | P2P tok/s | Change |
|---|---:|---:|---:|
| Qwen 4.05 bpw, CODE | 83.00 | 84.10 | +1.3% |
| Qwen 4.05 bpw, PROSE | 73.90 | 72.20 | −2.3% |
| Hy4 3.08 bpw, CODE | 37.80 | 41.30 | +9.3% |
| Hy4 3.08 bpw, PROSE | 35.40 | 42.20 | +19.2% |

Qwen reported 20,690 BAR1 launches on shutdown; Hy4 logged that bidirectional
P2P was active. Draft acceptance still differed between arms. Hy4 was faster
end to end on both workloads; Qwen showed no consistent advantage. Host
staging remains the default.

A later Hy4 repeat with fixed DFly2 block 4 and synchronous Expert Adapt
matched all emitted token IDs and the accepted/proposed draft counts in both
workloads: CODE 39.47 → 42.31 tok/s (+7.2%, 134/365 drafts accepted) and PROSE
40.30 → 44.55 tok/s (+10.6%, 145/331). This checks token parity on those workloads,
not bit-identical logits.

A separate Qwen CLI run forced the continuation with `--spec-follow` and
`--spec-oracle`, disabled suffix lookup, and used a 12-token prompt, 112 primary
slots/layer, and 8,400 peer slots. Both arms verified 32 four-token windows
at the same positions, accepted 96/96 forced drafts, and processed 61,440
routed rows in total. On the first Qwen P2P prototype, host staging reached
106.40 tok/s while direct P2P reached 102.04 tok/s (−4.1%).

Profiling that slowdown exposed three bottlenecks in the first Qwen P2P join:
1. `p2p_verify_join_scatter_kernel` launched 40–80 persistent workgroups on the
   verifier graph stream (`cs_`) while GPU 0's external compute stream (`st`)
   was executing primary expert GEMVs, and every block polled `mapped_flag` over
   PCIe every `s_sleep(1)` (~25 ns), doubling host `plan` / `prep` / DMA time.
2. Primary expert outputs crossed between `st` and the captured HIP graph on
   `cs_` through L1/L2-cached VRAM (`xm` and `parts_out`) instead of coherent
   uncached VRAM.
3. Empty staging waves on `st` still recorded and waited on `stage_done`.

Replacing the multi-block spin with a single-wave (`<<<1, 1>>>`) uncached-VRAM
doorbell wait (throttling host abort checks to 1-in-4,096 iterations), routing
both primary and peer FP16 expert rows through coherent uncached VRAM before a
post-wait widen on `cs_`, and skipping empty staging events reversed the Qwen
results on the same dual RX 7900 XTX setup:

| Qwen 4.05 bpw benchmark | Host tok/s | P2P tok/s | Change |
|---|---:|---:|---:|
| Forced-token CLI (32 × 4-token windows) | 106.30 | 114.04 | +7.3% |
| 64k server, CODE (no-think, mean of 2) | 83.20 | 98.35 | +18.2% |
| 64k server, PROSE (no-think, mean of 2) | 74.15 | 81.50 | +9.9% |
| 250k launcher, CODE (no-think, mean of 2) | 85.30 | 94.70 | +11.0% |
| 250k launcher, PROSE (no-think, mean of 2) | 72.35 | 79.15 | +9.4% |
| 250k launcher, CODE (thinking on, 512 tok) | 76.50 | 75.00 | −2.0% |
| 250k launcher, PROSE (thinking on, 512 tok) | 62.50 | 66.40 | +6.2% |

In the 250k thinking-on CODE run, greedy divergence changed MTP draft acceptance
(303/381 host vs 263/369 P2P). Host staging remains the default while P2P stays
opt-in.

Applying the same spin-wait and BAR1 lessons to Hy4 (`src/program/hy4_gpu.hip`,
`src/program/hy4_exl3_hip.hip`) — throttling PCIe `abort_flag` checks to
1-in-4,096 iterations in `moe_wait_kernel` and `copy_meta_wait_xr_kernel`,
splitting `p2p_wait_unpack_scatter_kernel` into a single-wave wait plus unpack,
moving the `moe_st -> main` doorbell into GPU 0 uncached VRAM under P2P,
separating BAR1 vs host bursts in `router_post_kernel`, and kicking the peer
queue with `hipStreamQuery` — improved both Hy4 paths:

| Hy4 3.08 bpw benchmark | Host tok/s | P2P tok/s | Change |
|---|---:|---:|---:|
| Fixed block 4 (`HY4_ADAPT_SYNC=1`), CODE (token-exact) | 41.93 *(was 39.47)* | 42.43–42.93 | +1.2% to +3.2% *(+7.5% vs prior host)* |
| Fixed block 4 (`HY4_ADAPT_SYNC=1`), PROSE (token-exact) | 43.12 *(was 40.30)* | 45.19–45.58 | +5.7% to +6.0% *(+13.1% vs prior host)* |
| 250k launcher (`auto` spec), CODE (no-think, mean of 2) | 38.70 | 43.25 | +11.8% |
| 250k launcher (`auto` spec), PROSE (no-think, mean of 2) | 36.50 | 38.95 | +6.7% |
| 250k launcher (`auto` spec), CODE (thinking on, 384 tok) | 34.70 | 41.10 | +18.4% |
