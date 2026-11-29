#!/usr/bin/env python3
"""Same-day two-GPU comparison: the compressed-EXL3 DFlash2 drafter vs MTP, CODE and PROSE.

Two RX 7900 XTX (gfx1100), the Qwen expert-peer tier on GPU 1, native experts, CPU assistance
off, full RAM residency, no repack, peer adaptation off, one binary for both arms, identical
cache/context/reserve settings and the same cap-4 draft window (--spec 4, --suffix-draft 0,
--lookup-chain 0).  MTP keeps its confidence policy (--spec-min-p 0.5); DFlash2 drafts at the
fixed cap - that distinction is recorded, not hidden.  16 measured requests: 2 quants x 2
drafters x 2 prompts x 2 runs, greedy (temperature=0, seed=1234), max 512 new tokens, no
prompt/checkpoint/conversation reuse; expert/OS caches stay warm between requests (startup is
excluded).  Coherence is judged from the saved decoded text; no bit-identity claim is made
between arms (they are different drafters; the target's near-tie run-to-run nondeterminism is a
documented limit).  Run:

  python tools/bench_dflash2_peer.py --engine BIN --model-3 DIR --model-4 DIR \
      --drafter DIR --tokenizer DIR --mtp DIR --output NEW-DIR
"""
import argparse
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('exl3_bench', ROOT / 'tools/exl3/bench.py')
bench = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bench)


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def source_state(output_dir):
    """HEAD plus a fingerprint of the engine's RUNTIME sources: tracked AND untracked (this port's
    new files are untracked, so a plain `git diff HEAD` hashes none of them).  Per-file SHA256s
    land in <output>/source-manifest.json; the aggregate hash goes into every row's metadata.
    Engine build inputs only (src/, include/, CMakeLists.txt) - tools/ drive the run, they are not
    in the binary."""
    try:
        listed = subprocess.run(['git', '-C', str(ROOT), 'ls-files', '--cached', '--others',
                                 '--exclude-standard'],
                                capture_output=True, text=True, check=True).stdout.splitlines()
        rels = sorted(p for p in listed
                      if (p.startswith(('src/', 'include/'))
                          and not p.startswith('src/kernels/cuda/clean'))
                      or p == 'CMakeLists.txt')
        manifest = {}
        for rel in rels:
            h = hashlib.sha256()
            with open(ROOT / rel, 'rb') as f:
                for chunk in iter(lambda: f.read(1 << 20), b''):
                    h.update(chunk)
            manifest[rel] = h.hexdigest()
        agg = hashlib.sha256()
        for rel in sorted(manifest):
            agg.update(rel.encode())
            agg.update(manifest[rel].encode())
        head = subprocess.run(['git', '-C', str(ROOT), 'rev-parse', 'HEAD'],
                              capture_output=True, text=True, check=True).stdout.strip()
        (output_dir / 'source-manifest.json').write_text(json.dumps(
            {'scope': 'engine runtime sources (src/, include/, CMakeLists.txt), tracked + untracked',
             'head': head, 'aggregate_sha256': agg.hexdigest(), 'files': manifest}, indent=1))
        return head, agg.hexdigest()
    except Exception as e:  # not a repo / git missing: say so, do not fail the benchmark
        return f'unknown ({e})', 'unknown'


def arm_args(arm, a):
    if arm == 'mtp':
        return ['--mtp', str(a.mtp), '--spec', '4', '--spec-min-p', '0.5']
    return ['--draft', 'dflash2', '--draft-model', str(a.drafter), '--spec', '4']


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('engine', 'model-3', 'model-4', 'drafter', 'tokenizer', 'mtp', 'output'):
        p.add_argument('--' + key, type=Path, required=True)
    p.add_argument('--max-new', type=int, default=512)
    p.add_argument('--rocm-lib', type=Path, default=None,
                   help='ROCm lib dir prepended to the engine\'s LD_LIBRARY_PATH (omit to inherit)')
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=False)  # never clobber a result
    tk = bench.load_tokenizer(a.tokenizer)
    short = lambda text: tk.encode('<|im_start|>user\n' + text +
        '<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n\n', parse_special=True)
    prompts = {'CODE': short('write a bubblesort algorithm in C code'),
               'PROSE': short('explain a PID controller ELI5')}
    (a.output / 'prompts.json').write_text(json.dumps(prompts))
    head, source_hash = source_state(a.output)
    summary = []
    try:
        cases = [('3.05', a.model_3, 165, 10200), ('4.05', a.model_4, 104, 7200)]
        for quant, model, slots, peer_slots in cases:
            for arm in ('mtp', 'dflash2'):
                out = a.output / (quant + '-' + arm)
                out.mkdir()
                # Discard inherited tuning, not the runtime library search path (as the release
                # comparison does); tested runtime defaults stay on.
                env = {k: v for k, v in os.environ.items() if not k.startswith('STRATA_')}
                env.update(HIP_VISIBLE_DEVICES='0,1', STRATA_AUX_CPUS='off',
                           STRATA_EXL3_CPU_TIER='0', STRATA_EXL3_PEER_ADAPT='0',
                           STRATA_EXL3_RESIDENT='all')
                if a.rocm_lib:   # prepend, keep whatever the caller already had
                    env['LD_LIBRARY_PATH'] = str(a.rocm_lib) + (
                        ':' + env['LD_LIBRARY_PATH'] if env.get('LD_LIBRARY_PATH') else '')
                args = ['--exl3', str(model), '--ple-exl3', str(model / 'ngram_embedding.safetensors'),
                        '--expert-profile', str(ROOT / 'data/expert-profile.bin'),
                        '--expert-cache', str(slots), '--expert-ram-cache', '0',
                        '--peer-device', '1', '--peer-slots', str(peer_slots),
                        '--vram-reserve-mib', '2048', '--peer-reserve-mib', '4096',
                        '--prefill', '8192', '--max-context', '65536', '--kv', 'int8',
                        '--ple-io', 'direct', '--prompt-cache', '0',
                        '--conversation-cache-slots', '0', '--prompt-cache-every', '0',
                        # the cap-4 window for BOTH arms; the suffix drafter (+2) and the lookup
                        # chain are off explicitly so MTP does not silently run width 6
                        '--suffix-draft', '0', '--lookup-chain', '0',
                        *arm_args(arm, a)]
                recorded_env = {k: v for k, v in env.items()
                                if k.startswith('STRATA_') or k in ('HIP_VISIBLE_DEVICES', 'LD_LIBRARY_PATH')}
                cfg = {'cwd': str(ROOT), 'env': recorded_env, 'args': args, 'lib_dirs': [],
                       'tokenizer': str(a.tokenizer)}
                (out / 'config.json').write_text(json.dumps(cfg, indent=2))
                command = [str(a.engine.resolve()), '--serve', *args]
                metadata = {'arm': arm, 'quant': quant, 'binary_sha256': sha(a.engine),
                            'source_head': head, 'source_runtime_sha256': source_hash,
                            'command': command, 'started': time.strftime('%Y-%m-%dT%H:%M:%S%z')}
                (out / 'manifest.json').write_text(json.dumps(metadata, indent=2))
                inherited = os.environ.copy()
                eng = None
                try:
                    # Engine merges env onto the inherited one; keep it sanitized during construction.
                    try:
                        os.environ.clear(); os.environ.update(env)
                        eng = bench.Engine(command, cfg, out)
                    finally:
                        os.environ.clear(); os.environ.update(inherited)
                    deadline = time.monotonic() + 900
                    while not eng.receive(deadline).startswith('READY '):
                        pass
                    print(f'{quant} {arm}: ready', flush=True)
                    for name, ids in prompts.items():
                        for run in (1, 2):
                            start = time.monotonic()
                            eng.send(f'GEN {a.max_new} temperature=0 seed=1234 ckpt=0 ' + ','.join(map(str, ids)))
                            generated = []
                            deadline = time.monotonic() + 600
                            while True:
                                line = eng.receive(deadline)
                                if line.startswith('T '):
                                    generated.append(int(line.split()[1]))
                                if line.startswith('DONE '):
                                    break
                            f = line.split()
                            count, prompt_n, pp_ms, dec_ms = int(f[1]), int(f[2]), float(f[3]), float(f[4])
                            reused, read = int(f[8]), int(f[14])
                            if (reused != 0 or read != len(ids) or count <= 0
                                    or count != len(generated)
                                    or not all(map(math.isfinite, (pp_ms, dec_ms)))):
                                raise RuntimeError(f'Invalid benchmark counts/cache reuse: {line}; '
                                                   f'ids={len(ids)} outputs={len(generated)}')
                            row = {**metadata, 'prompt': name, 'run': run, 'input_tokens': prompt_n,
                                   'read_tokens': read, 'reused_tokens': reused,
                                   'generated_tokens': count, 'prefill_ms': pp_ms, 'decode_ms': dec_ms,
                                   'prefill_tokens_s': read * 1000 / pp_ms if pp_ms else None,
                                   'decode_tokens_s': count * 1000 / dec_ms if dec_ms else None,
                                   'wall_s': time.monotonic() - start, 'finish': f[5],
                                   'accepted': int(f[6]), 'offered': int(f[7]),
                                   'output_ids': generated, 'text': tk.decode(generated), 'done': line}
                            summary.append(row)
                            (out / f'{name}-{run}.json').write_text(json.dumps(row, indent=2))
                            print(f'{quant} {arm} {name} {run}: PP {row["prefill_tokens_s"]:.1f} tok/s; '
                                  f'decode {row["decode_tokens_s"]:.2f} tok/s; {count} tokens; '
                                  f'accepted {row["accepted"]}/{row["offered"]}; finish {row["finish"]}',
                                  flush=True)
                finally:
                    if eng is not None:
                        eng.close()
                    # the memory story of this arm, as the engine itself reported it
                    mem = {}
                    try:
                        log = (out / 'engine.stderr.log').read_text(errors='replace')
                        for key, pat in (
                                ('peer_tier', r'EXL3 peer tier on device \d+: (\d+) static experts \(([\d.]+) GiB\)'),
                                ('primary_stream', r'EXL3 expert stream ready \((\d+) slots/layer, ([\d.]+) GiB device'),
                                ('prefill_chunk', r'chunk of (\d+) tokens do not fit .*trying a (\d+)-token chunk'),
                                ('drafter', r'dflash2: bound[^\n]*\((\d+) rows, shared, no copy\); drafter (\d+) MiB of VRAM'),
                                ('mtp_layer', r'^.*mtp[^\n]*MiB[^\n]*$',)):
                            import re
                            m = re.search(pat, log, re.M)
                            if m:
                                mem[key] = m.groups()
                        (out / 'memory.json').write_text(json.dumps(mem, indent=2))
                    except OSError:
                        pass
    finally:
        (a.output / 'results.json').write_text(json.dumps(summary, indent=2))
    return 0


if __name__ == '__main__':
    sys.exit(main())
