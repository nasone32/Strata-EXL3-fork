# Mistral 5 native CLI

```text
include/strata/mistral5/engine.hpp - Mistral 5 (NemoChonk) EXL3-INT8 engine path.
This engine is built only for Strata's wave32 HIP backend (STRATA_ENABLE_HIP).  CUDA, the gfx906/wave64
compatibility backend, and SYCL do not provide strata_mistral5; generate.cpp recognizes those configs and refuses
them with an unsupported-family diagnostic instead.
True when config.json declares the consolidated Mistral 5 (mistral5 / Mistral5ForCausalLM) layout.
This function is supplied by strata_mistral5 and is therefore available only in a wave32 HIP build that links it.
Process entry point supplied by strata_mistral5.  This is not the normal Strata EXL3 command-line interface.

Implemented options:
  --exl3 DIR                 model directory and the option used by generate.cpp's family dispatch
  --model DIR, --model-dir DIR
                             aliases accepted when run() is called directly
  --tokens CSV, --tokens-file PATH, --serve
                             CLI prompt, prompt file, or the line-oriented serve protocol
  --max-new N, --n N         generated-token limit
  --max-context N, --ctx N   context size >= 256 (native 16384, launcher 65536)
  --prefill N, --chunk N     prefill window 1..8192; auto selects the family default 512
  --kv q8_0|q8|fp32          Hadamard Q8 (launcher default) or FP32 (native default)
  --kv-resident N            Q8 streaming: omit for auto, 0 disables, otherwise >= 256
  --draft mtp|suffix         bundled MTP (launcher default) or suffix (native default)
  --spec N                   draft window 0..7; zero disables drafting
  --parallel N, --batch N, --slots N
                             1..4 request slots; --batch-mtp / --no-batch-mtp
  --prompt-cache N           0..64 prompt checkpoints (default 12)
  --prompt-cache-every N     0..10000000 tokens (default 4096)
  --vision                   accept image embeddings
  --prefill-borrow, --no-prefill-borrow
                             borrow expert cache space for prefill scratch
  --session-save-reclaim, --session-min-free-mib N, --conversation-cache-min-free-mib N,
  --memory-limit-mib N       disk and host memory guards
  --peer-device N            peer GPU index
  --reserve MIB, --vram-reserve-mib MIB
                             primary VRAM reserve (engine default: 640 MiB)
  --cpu auto|on|off, --cpu-threads 1..256, --cpu-experts 1..80
     Single-GPU mul24 cold routes only. No pool without the RAM expert arena.
  --peer-reserve MIB, --peer-reserve-mib MIB
                             peer VRAM reserve (engine default: 1700 MiB)
  --peer-p2p off|auto|on     peer copies: disabled, probed, or required (default: auto)
  --enable-p2p               alias for --peer-p2p auto
  --dump-layer0 DIR          layer-0 diagnostic dump

generate.cpp handles --gpu before family dispatch; run() itself does not implement GPU selection.

Prefill and experimental environment options:
  STRATA_M5_MOE_MR=0 disables grouped multi-row MoE and 4-deep MoE prefetch; STRATA_M5_MOE_MR=1 forces it.
     Automatic on all-gfx1100 runs with fast wave32 decode. Compacts multi-row routes (2..8 tokens)
     by expert ID to share EXL3 decoding across MR1/MR2/MR4, and uses 4-tile/4-deep prefetch for T=1.
  STRATA_M5_DENSE6=0 disables dense 6-bit register prefetch; STRATA_M5_DENSE6=1 forces it.
     Automatic on all-gfx1100 runs. Requires the fast wave32 path and a multiple of 32 K tiles.
     Covers 1..8 rows, with the original split-K boundaries and FP32 accumulation order.
  STRATA_M5_EP=0 disables expert parallelism; STRATA_M5_EP=1 forces it.
     Automatic on compatible pairs of gfx1100 GPUs when the split fits. Requires HIP Graph
     and bidirectional peer access. The primary runs all target blocks; the peer also runs the head
     and optional MTP layer. --reserve and --peer-reserve control VRAM admission.
  STRATA_M5_GRAPH=0 disables HIP Graph; STRATA_M5_GRAPH=1 forces it.
     Compatible all-gfx1100 runs automatically capture decode and verification by device,
     window width and dense/sparse DSA mode. Native MTP
     feeds verification asynchronously. The host consumes the completed window via a result event.
     Supports FP32 and Q8; excludes FP8, host-managed expert cache, forced routes, legacy chunk-variant
     projections, block profiling and tensor dumps. Prefill stays outside capture.
  STRATA_M5_FAST_PF=0
     disable direct WMMA prefill, enabled by default on supported RDNA3/4 devices. FP16 rotation and different
     reduction order can change logits and greedy token IDs. Verification and single-token decode stay separate.
  STRATA_M5_MTP=1
     use the bundled sequential drafter instead of suffix proposals during greedy decoding with --spec > 0.
     STRATA_M5_MTP_DEPTH=1..3 limits the depth (default 3). MTP has separate caches; KV_Q8=1 also stores its
     K, V and indexer keys as Hadamard-rotated Q8 groups.
  STRATA_M5_KV_Q8=1
     store target and native-MTP K, V and indexer keys in normalized Hadamard groups of 64 with INT8 codes and
     FP16 scales. This uses 660 bytes per token per target DSA layer and 660 per MTP context token when MTP is on.
     Incompatible with the experimental FP8 cache options.
  STRATA_M5_PACKED_HEAD=1
     packed-load LM head; real-model logits rows 1..8 matched bitwise on gfx1100. Other architectures are
     unmeasured.
  STRATA_M5_GDP_REG=1
     exact-shape register-resident GDP recurrence; directed state/snapshot validation and Layer-0 bitwise parity
     passed, with a zero-spill audit. Measured only on gfx1100.
  STRATA_M5_PF_Q16=1
     only for admitted dense/shared matrices with rows >= 64; grouped experts are excluded. FP16 activation and
     GEMM reduction differences were quantified, not eliminated. Measured only on gfx1100, with no bitwise claim.
  STRATA_M5_PROFILE=1
     opt-in block timers and head timing, reported as M5PROFILE lines for windows of at most 8 rows.

These arms are not universal defaults. Except for the gfx1100 results stated above, no runtime validation on other
architectures is claimed.

Unsupported normal-EXL3 options and unknown flags are rejected with exit code 2.
Examples: --resident, --expert-cache, --drafter, --no-mtp, --peer-prefill-pipe, --ple-file.
The launcher handles --temperature, --top-p, --top-k and --hipblaslt-tuning.
Explicit engine flags override the corresponding legacy environment settings.
CLI decoding is greedy;
sampling is configured with GEN key=value fields in the serve protocol, not by the similarly named CLI options.
GEN sampling supports true top_k=0 for temperature>0: the full adjusted-logit vocabulary is ordered by
descending logit/lower ID ties, then top_p, raw-logit min_p, temperature/renormalization, and one Philox draw
at (seed,counter+row).  Default top_p=1 uses a Mistral-local ordered-prefix device path; general top_p<1 and
penalties use a full-sort host fallback.  Greedy and positive top_k retain their previous paths.  The server
preserves top_k=0 as 0 only for Mistral; values above 64 and other families keep their compatibility mapping.
Serial GEN also accepts logprobs=-1 (disabled) or logprobs=K for K in 0..20.  K=0 emits only the chosen token's
raw-vocabulary logprob; K>0 emits the chosen value plus K raw-vocabulary top entries (the chosen ID may repeat).
Each finite `LP <id> <chosen> [top-id:top-logprob ...]` line immediately precedes its T, including EOS.  Logits are
read before temperature/penalties/filters, log-sum-exp is double precision, and ties use lower token IDs.  Device
picks use compact device records; the existing host-logits fallback formats pinned raw rows.  Requesting LP never
enables that fallback by itself. READY advertises `serial_lp` and, for BGEN/BGENI, `batch_lp`. GENI lacks LP.
Nonfinite logits are errors and are never emitted.  The ordered-prefix device path is correctness-first and
can be slow for a flat full-vocabulary distribution.
```
