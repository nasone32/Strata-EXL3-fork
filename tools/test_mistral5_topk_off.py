#!/usr/bin/env python3
"""Independent directed references for Mistral 5's true top_k=0 sampler.

For Mistral 5, general top_p<1 and penalties use synchronous host full-sort; the no-penalty device top_p=1 path
uses full-vocabulary ordering.  Other families retain the shared 0==64 compatibility and are not runtime-validated
by these CPU references.  CPU reference tests always run.  Set STRATA_M5_TOPK_OFF_GPU=1 to execute the same
fixtures through the real HIP engine (STRATA_M5_BINARY and STRATA_MISTRAL5_MODEL can override their defaults).
No shared sampler code is used by the reference implementation below.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import os
from pathlib import Path
import struct
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
ENGINE_SOURCE = (ROOT / "src" / "mistral5" / "mistral5_engine.cu").read_text(encoding="utf-8")
MASK32 = (1 << 32) - 1
MASK64 = (1 << 64) - 1


def f32(value):
    return struct.unpack("<f", struct.pack("<f", float(value)))[0]


def philox_uniform(seed, counter):
    """Independent Philox 4x32-10 transcription; counter is a full unsigned 64-bit value."""
    c0, c1 = counter & MASK32, (counter >> 32) & MASK32
    c2, c3 = seed & MASK32, (seed >> 32) & MASK32
    for key in range(10):
        hi0 = ((0x9E3779B9 * c0) >> 32) & MASK32
        hi1 = ((0xBB67AE85 * c2) >> 32) & MASK32
        lo0 = (0x9E3779B9 * c0) & MASK32
        lo1 = (0xBB67AE85 * c2) & MASK32
        c0, c1, c2, c3 = (hi1 ^ c1 ^ key) & MASK32, lo1, (hi0 ^ c3) & MASK32, lo0
    return (c0 >> 8) / 16777216.0


@dataclass
class Case:
    name: str
    kind: str
    rows: list[list[float]]
    top_k: int = 0
    top_p: float = 1.0
    min_p: float = 0.0
    temperature: float = 1.0
    seed: int = 123
    counter: int = (1 << 32) + 7
    last_n: int = 0
    repeat: float = 1.0
    freq: float = 0.0
    present: float = 0.0
    history: list[int] | None = None

    def __post_init__(self):
        self.top_p = f32(self.top_p)
        self.min_p = f32(self.min_p)
        self.temperature = f32(self.temperature)
        self.repeat = f32(self.repeat)
        self.freq = f32(self.freq)
        self.present = f32(self.present)
        self.rows = [[f32(x) for x in row] for row in self.rows]
        self.history = list(self.history or [])


def adjusted(row, case):
    values = list(row)
    if case.last_n and (case.repeat != 1.0 or case.freq != 0.0 or case.present != 0.0):
        hist = case.history
        selected = hist[-case.last_n:] if case.last_n > 0 else hist
        for token in sorted(set(selected)):
            count = selected.count(token)
            value = values[token]
            if case.repeat != 1.0:
                value = f32(value / case.repeat if value > 0 else value * case.repeat)
            values[token] = f32(value - f32(f32(count * case.freq) + case.present))
    return values


def ordered_distribution(row, case, row_index=0, positive_device=False):
    """Return (ordered IDs, final raw logits, weights, sum), independently of engine code."""
    values = adjusted(row, case)
    ids = sorted(range(len(values)), key=lambda token: (-values[token], token))
    if case.top_k > 0:
        ids = ids[:min(case.top_k, len(ids))]
    maximum = values[ids[0]]
    raw = [math.exp(float(values[token]) - float(maximum)) for token in ids]
    keep = len(ids)
    if case.top_p < 1.0:
        total = sum(raw)
        cumulative = 0.0
        for i, value in enumerate(raw):
            cumulative += value / total
            if cumulative >= float(case.top_p):
                keep = i + 1
                break
    ids, raw = ids[:keep], raw[:keep]
    if case.min_p > 0.0:
        threshold = f32(values[ids[0]] + f32(math.log(case.min_p)))
        for i, token in enumerate(ids):
            if values[token] < threshold:
                keep = i
                break
        ids, raw = ids[:max(1, keep)], raw[:max(1, keep)]
    if positive_device:
        inv_t = f32(1.0 / case.temperature)
        scaled = [f32(values[token] * inv_t) for token in ids]
        scaled_max = max(scaled)
        weights = [math.exp(float(value) - float(scaled_max)) for value in scaled]
    else:
        scaled_max = float(values[ids[0]]) / float(case.temperature)
        weights = [math.exp(float(values[token]) / float(case.temperature) - scaled_max) for token in ids]
    return ids, weights, sum(weights)


def canonical_pick(row, case, row_index=0, positive_device=False):
    ids, weights, total = ordered_distribution(row, case, row_index, positive_device)
    draw = philox_uniform(case.seed, (case.counter + row_index) & MASK64)
    cumulative = 0.0
    for token, weight in zip(ids, weights):
        cumulative += weight / total
        if draw < cumulative:
            return token
    return ids[-1]


class MT19937_64:
    """Standard MT19937-64, used only for the unchanged legacy positive-top_k host fixture."""
    def __init__(self, seed):
        self.mt = [seed & MASK64]
        for i in range(1, 312):
            self.mt.append((6364136223846793005 * (self.mt[-1] ^ (self.mt[-1] >> 62)) + i) & MASK64)
        self.index = 312

    def next(self):
        if self.index >= 312:
            for i in range(312):
                x = (self.mt[i] & 0xFFFFFFFF80000000) | (self.mt[(i + 1) % 312] & 0x7FFFFFFF)
                self.mt[i] = self.mt[(i + 156) % 312] ^ (x >> 1) ^ (0xB5026F5AA96619E9 if x & 1 else 0)
            self.index = 0
        x = self.mt[self.index]
        self.index += 1
        x ^= (x >> 29) & 0x5555555555555555
        x ^= (x << 17) & 0x71D67FFFEDA60000
        x ^= (x << 37) & 0xFFF7EEE000000000
        return (x ^ (x >> 43)) & MASK64


def legacy_positive_host_pick(row, case):
    """The old host branch: temperature-scaled shortlist, its historical filter loop, and mt19937_64."""
    values = adjusted(row, case)
    ids = sorted(range(len(values)), key=lambda token: -values[token])[:min(case.top_k, len(values))]
    maximum = values[ids[0]]
    probabilities = [math.exp((float(values[token]) - float(maximum)) / float(case.temperature)) for token in ids]
    total = sum(probabilities)
    keep = len(ids)
    cumulative = 0.0
    for i, probability in enumerate(probabilities):
        pi = probability / total
        if case.min_p > 0.0 and pi < float(case.min_p) * (probabilities[0] / total):
            keep = max(1, i)
            break
        cumulative += pi
        if cumulative >= float(case.top_p):
            keep = i + 1
            break
    keep = max(1, min(keep, len(ids)))
    rng = MT19937_64(case.seed)
    draw = (rng.next() / 18446744073709551616.0) * sum(probabilities[:keep])
    for i in range(keep):
        draw -= probabilities[i]
        if draw <= 0.0:
            return ids[i]
    return ids[keep - 1]


def fixtures():
    cases = []
    uniform = [[0.0] * 130 for _ in range(8)]
    for rows in (2, 3, 8):
        cases.append(Case(f"uniform_device_r{rows}", "device", uniform[:rows], seed=123 + rows))
    for batch in range(4):
        cases.append(Case(f"uniform_device_b{batch}", "device", uniform,
                          counter=(1 << 32) + 100 + batch * 8, seed=991))
        cases.append(Case(f"uniform_host_b{batch}", "host", uniform,
                          counter=(1 << 32) + 200 + batch * 8, seed=992))

    equality = [[-50.0] * 130 for _ in range(8)]
    for row in equality:
        row[0] = 0.0
        row[70] = f32(math.log(0.5))
        row[100] = f32(math.log(0.25))
    for batch in range(4):
        cases.append(Case(f"minp_equality_{batch}", "device", equality, min_p=0.5,
                          counter=(1 << 32) + 300 + batch * 8, seed=773))

    renorm = [[-50.0] * 130 for _ in range(3)]
    for row in renorm:
        row[0], row[65], row[100], row[127] = 0.0, f32(math.log(0.5)), f32(math.log(0.25)), f32(math.log(0.125))
    cases.append(Case("minp_renorm_beyond64", "device", renorm, min_p=0.2, temperature=2.0, seed=818))
    cases.append(Case("minp_renorm_host", "host", renorm, min_p=0.2, temperature=2.0, seed=818))

    cases.append(Case("topp_ties", "host", uniform[:3], top_p=0.75, temperature=0.7, seed=919))
    ordered = [[-50.0] * 130 for _ in range(3)]
    for row in ordered:
        for token, probability in ((0, 0.4), (70, 0.3), (100, 0.2), (129, 0.1)):
            row[token] = f32(math.log(probability))
    cases.append(Case("filter_temperature_order", "host", ordered, top_p=0.75, min_p=0.3,
                      temperature=0.5, seed=1020))

    penalized = [[f32(((token * 37) % 131 - 65) * 0.05) for token in range(130)] for _ in range(3)]
    cases.append(Case("penalties", "host", penalized, top_p=0.9, min_p=0.05, temperature=0.8,
                      seed=1121, last_n=4, repeat=1.4, freq=0.3, present=0.7,
                      history=[1, 70, 100, 70]))

    distinct = [[f32(((token * 37) % 131 - 65) * 0.05) for token in range(130)] for _ in range(3)]
    for top_k in (1, 20, 64):
        cases.append(Case(f"positive_device_{top_k}", "positive_device", distinct, top_k=top_k,
                          top_p=0.9, min_p=0.05, temperature=0.8, seed=1200 + top_k))
    for seed in (17, 99):
        cases.append(Case(f"positive_host_{seed}", "positive_host", distinct[:1], top_k=20,
                          top_p=0.9, min_p=0.05, temperature=0.8, seed=seed, counter=seed))
    cases.append(Case("greedy_host", "host", penalized[:1], temperature=0.0, last_n=4,
                      repeat=1.4, freq=0.3, present=0.7, history=[1, 70, 100, 70]))
    cases.append(Case("greedy_device", "positive_device", distinct, top_k=20, temperature=0.0))

    nonfinite = [[0.0] * 130 for _ in range(3)]
    nonfinite[0][70] = float("nan")
    nonfinite[1][70] = float("inf")
    nonfinite[2][70] = float("-inf")
    cases.append(Case("nonfinite_device", "device", nonfinite))
    cases.append(Case("nonfinite_host", "host", nonfinite))
    return cases


def write_cases(path, cases):
    with open(path, "wb") as file:
        for case in cases:
            history = ",".join(str(x) for x in case.history) or "-"
            header = (f"{case.name} {case.kind} {len(case.rows)} {len(case.rows[0])} {case.top_k} "
                      f"{case.top_p!r} {case.min_p!r} {case.temperature!r} {case.seed} {case.counter} "
                      f"{case.last_n} {case.repeat!r} {case.freq!r} {case.present!r} {history}\n")
            file.write(header.encode())
            for row in case.rows:
                file.write(struct.pack(f"<{len(row)}f", *row))


def parse_results(text):
    results, errors, flags, times = {}, {}, {}, {}
    for line in text.splitlines():
        fields = line.split()
        if fields[:1] == ["M5RESULT"]:
            results[(fields[1], int(fields[2]))] = int(fields[3])
        elif fields[:1] == ["M5ERROR"]:
            errors[(fields[1], int(fields[2]))] = " ".join(fields[3:])
        elif fields[:1] == ["M5FLAG"]:
            flags[fields[1]] = int(fields[2])
        elif fields[:1] == ["M5TIME"]:
            times[(fields[1], int(fields[2]))] = float(fields[3])
    return results, errors, flags, times


class SourceContract(unittest.TestCase):
    def test_local_dispatch_precedes_shared_and_misrouted_fallback_is_refused(self):
        start = ENGINE_SOURCE.index("const bool greedy = sampling == nullptr")
        local = ENGINE_SOURCE.index("k_sample_topk_off_prefix<<<n_head_rows", start)
        shared = ENGINE_SOURCE.index("strata::kernels::sample_tokens_graph(wh.logits", start)
        self.assertLess(local, shared)
        self.assertIn("top_k=0 nucleus/penalty sampling requires the host-logits fallback", ENGINE_SOURCE)
        self.assertIn("smp.top_k == 0 && smp.temperature > 0.0f && smp.top_p < 1.0f", ENGINE_SOURCE)
        self.assertNotIn("sampled_k(", ENGINE_SOURCE)

    def test_full_vocab_scratch_is_allocated_and_admitted(self):
        self.assertIn("ws_est += m5_topk_off_scratch_bytes(8, cfg.n_vocab)", ENGINE_SOURCE)
        self.assertIn("CK(cudaMalloc(&wh.topk_off_scratch, wh.topk_off_scratch_bytes))", ENGINE_SOURCE)
        self.assertIn("counter + (uint64_t)row", ENGINE_SOURCE)


class IndependentReferences(unittest.TestCase):
    def test_philox_known_vector_and_high_counter(self):
        self.assertEqual(philox_uniform(0, 0), 0.9584041237831116)
        self.assertNotEqual(philox_uniform(123, 7), philox_uniform(123, (1 << 32) + 7))
        self.assertNotEqual(philox_uniform(123, (1 << 32) + 7), philox_uniform(123, (1 << 32) + 8))

    def test_fixtures_make_cap_and_filter_order_observable(self):
        cases = {case.name: case for case in fixtures()}
        uniform = cases["uniform_device_r8"]
        new = {canonical_pick(uniform.rows[0], uniform, row) for row in range(8)}
        capped = dict(uniform.__dict__)
        capped["top_k"] = 64
        old = {canonical_pick(uniform.rows[0], Case(**capped), row) for row in range(8)}
        self.assertTrue(all(0 <= token < 130 for token in new))
        self.assertTrue(all(0 <= token < 64 for token in old))

        equality = cases["minp_equality_0"]
        ids, _, _ = ordered_distribution(equality.rows[0], equality)
        self.assertEqual(ids, [0, 70])
        ties = cases["topp_ties"]
        ids, _, _ = ordered_distribution(ties.rows[0], ties)
        self.assertEqual(ids, list(range(98)))
        renorm = cases["minp_renorm_beyond64"]
        ids, weights, _ = ordered_distribution(renorm.rows[0], renorm)
        self.assertEqual(ids, [0, 65, 100])
        self.assertAlmostEqual(weights[1] / weights[0], math.sqrt(0.5), delta=1e-8)

        order = cases["filter_temperature_order"]
        ids, _, _ = ordered_distribution(order.rows[0], order)
        self.assertEqual(ids[:3], [0, 70, 100])
        self.assertNotIn(129, ids)
        values = adjusted(order.rows[0], order)
        raw_order = sorted(range(len(values)), key=lambda token: (-values[token], token))

        for mode in ("temperature_first", "min_p_first"):
            scaled = {token: (values[token] / order.temperature if mode == "temperature_first" else values[token])
                      for token in raw_order}
            kept = raw_order
            raw_weights = [math.exp(scaled[token] - scaled[kept[0]]) for token in kept]
            if mode == "min_p_first":
                threshold = f32(values[kept[0]] + f32(math.log(order.min_p)))
                cut = next((i for i, token in enumerate(kept) if values[token] < threshold), len(kept))
                kept, raw_weights = kept[:cut], raw_weights[:cut]
            total = sum(raw_weights)
            cumulative = 0.0
            cut = len(kept)
            for i, weight in enumerate(raw_weights):
                cumulative += weight / total
                if cumulative >= order.top_p:
                    cut = i + 1
                    break
            self.assertEqual(kept[:cut], [0, 70], mode)


@unittest.skipUnless(os.environ.get("STRATA_M5_TOPK_OFF_GPU") == "1", "opt-in HIP fixture execution")
class EngineFixtures(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.binary = Path(os.environ.get("STRATA_M5_BINARY", ROOT / "build-qwen-exl3-hip" / "strata"))
        cls.model = Path(os.environ.get("STRATA_MISTRAL5_MODEL",
            "./models/NemoChonk-Nano-95B-A7B-Preview-EXL3-INT8-3.25bpw"))
        if not cls.binary.is_file() or not (cls.model / "config.json").is_file():
            raise unittest.SkipTest("Mistral binary/checkpoint not available")
        cls.cases = fixtures()
        cls.tmp = tempfile.TemporaryDirectory()
        case_file = Path(cls.tmp.name) / "cases.bin"
        write_cases(case_file, cls.cases)
        env = dict(os.environ, STRATA_M5_SAMPLER_CASES=str(case_file))
        rocm_lib = Path("/opt/rocm/core-7.14/lib")
        if rocm_lib.is_dir():
            env["LD_LIBRARY_PATH"] = str(rocm_lib) + os.pathsep + env.get("LD_LIBRARY_PATH", "")
        run = subprocess.run([str(cls.binary), "--exl3", str(cls.model)], env=env,
                             capture_output=True, text=True, timeout=180)
        if run.returncode:
            raise AssertionError(run.stdout + run.stderr)
        cls.results, cls.errors, cls.flags, cls.times = parse_results(run.stdout)
        cls.output = run.stdout + run.stderr

    @classmethod
    def tearDownClass(cls):
        if hasattr(cls, "tmp"):
            cls.tmp.cleanup()

    def test_exact_device_and_host_picks(self):
        for case in self.cases:
            if case.name.startswith("nonfinite") or case.kind == "positive_host" or case.temperature <= 0:
                continue
            for row_index, row in enumerate(case.rows):
                with self.subTest(case=case.name, row=row_index):
                    expected = canonical_pick(row, case, row_index, case.kind == "positive_device")
                    self.assertEqual(self.results.get((case.name, row_index)), expected, self.output)

    def test_beyond_64_uniform_survival_and_old_new_difference(self):
        picked = [value for (name, _), value in self.results.items() if name.startswith("uniform_device")]
        self.assertTrue(any(token >= 64 for token in picked), picked)
        self.assertTrue(any(token < 64 for token in picked), picked)
        capped = [value for (name, _), value in self.results.items() if name.startswith("minp_equality")]
        self.assertIn(70, capped)

    def test_rows_use_counter_plus_row(self):
        for rows in (2, 3, 8):
            case = next(c for c in self.cases if c.name == f"uniform_device_r{rows}")
            batch = [self.results[(case.name, row)] for row in range(rows)]
            singles = []
            for row in range(rows):
                single = Case(f"single_{row}", "host", [case.rows[row]], seed=case.seed,
                              counter=case.counter + row)
                singles.append(canonical_pick(single.rows[0], single))
            self.assertEqual(batch, singles)

    def test_positive_host_legacy_regression(self):
        for case in self.cases:
            if case.kind != "positive_host":
                continue
            expected = legacy_positive_host_pick(case.rows[0], case)
            self.assertEqual(self.results.get((case.name, 0)), expected, self.output)

    def test_greedy_regression(self):
        for case in self.cases:
            if case.temperature > 0:
                continue
            for row_index, row in enumerate(case.rows):
                values = adjusted(row, case)
                expected = max(range(len(values)), key=lambda token: (values[token], -token))
                self.assertEqual(self.results.get((case.name, row_index)), expected)

    def test_nonfinite_errors_and_never_emits(self):
        for row in range(3):
            self.assertEqual(self.results.get(("nonfinite_device", row)), -1)
            self.assertIn("nonfinite", self.errors.get(("nonfinite_host", row), ""))
        self.assertEqual(self.flags.get("nonfinite_device"), 1)


if __name__ == "__main__":
    unittest.main()
