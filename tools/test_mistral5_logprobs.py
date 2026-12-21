#!/usr/bin/env python3
"""Independent raw-vocabulary logprob references for the native Mistral 5 serial GEN path.

CPU reference tests always run.  Set STRATA_M5_LOGPROB_GPU=1 to execute the same fixtures through the real HIP
host/device record kernels (STRATA_M5_BINARY and STRATA_MISTRAL5_MODEL override their defaults).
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
BINARY = Path(os.environ.get("STRATA_M5_BINARY", ROOT / "build-qwen-exl3-hip" / "strata"))
MODEL = Path(os.environ.get("STRATA_MISTRAL5_MODEL",
    "./models/NemoChonk-Nano-95B-A7B-Preview-EXL3-INT8-3.25bpw"))


def f32(value):
    return struct.unpack("<f", struct.pack("<f", float(value)))[0]


@dataclass
class Case:
    name: str
    rows: list[list[float]]
    chosen: list[int]
    k: int

    def __post_init__(self):
        self.rows = [[f32(value) for value in row] for row in self.rows]


def reference(row, chosen, k):
    """Independent sequential-double max-subtracted LSE and raw-logit/lower-ID ordering."""
    if any(not math.isfinite(value) for value in row):
        raise ValueError("nonfinite logits")
    maximum = max(row)
    total = sum(math.exp(float(value) - float(maximum)) for value in row)
    log_z = float(maximum) + math.log(total)
    order = sorted(range(len(row)), key=lambda token: (-row[token], token))[:min(k, len(row))]
    return (float(row[chosen]) - log_z,
            [(token, float(row[token]) - log_z) for token in order])


def fixtures():
    tied = [[-7.0] * 130 for _ in range(3)]
    for row in tied:
        row[0] = row[70] = row[129] = 4.0
        row[1] = row[2] = 4.0
    tied[1][5] = 9.0
    tied[2][119] = 12.0
    large = [[-f32(3.0e38)] * 4096 for _ in range(2)]
    for row in large:
        row[2] = row[5] = row[100] = f32(3.0e38)
        row[4095] = f32(-3.0e38)
        row[17] = f32(1.0e30)
    large[1][3000] = f32(2.0e38)
    return [
        Case("ties_chosen_outside", tied, [129, 0, 1], 4),
        Case("chosen_only", tied[:1], [70], 0),
        Case("k_exceeds_vocab", [[1.0, 1.0, -2.0]], [2], 20),
        Case("large_finite", large, [4095, 17], 5),
        Case("distinct_rows", [
            [0.0, 1.0, 3.0, 2.0],
            [4.0, 4.0, 1.0, 0.0],
            [-5.0, 8.0, 7.0, 7.0],
        ], [0, 1, 3], 3),
        Case("nonfinite_window", [
            [0.0, float("nan"), 1.0],
            [0.0, float("inf"), 1.0],
            [0.0, float("-inf"), 1.0],
        ], [0, 0, 0], 2),
    ]


def write_cases(path, cases):
    with open(path, "wb") as file:
        for case in cases:
            for kind in ("host", "device"):
                chosen = ",".join(str(value) for value in case.chosen)
                header = f"{case.name}_{kind} {kind} {len(case.rows)} {len(case.rows[0])} {case.k} {chosen}\n"
                file.write(header.encode())
                for row in case.rows:
                    file.write(struct.pack(f"<{len(row)}f", *row))


def parse_output(text):
    records, errors = {}, {}
    for line in text.splitlines():
        fields = line.split()
        if fields[:1] == ["M5LP"]:
            key = (fields[1], int(fields[2]))
            records[key] = (int(fields[3]), float(fields[4]),
                            [(int(item.split(":", 1)[0]), float(item.split(":", 1)[1]))
                             for item in fields[5:]])
        elif fields[:1] == ["M5LPERR"]:
            errors[(fields[1], int(fields[2]))] = " ".join(fields[3:])
    return records, errors


class IndependentReferences(unittest.TestCase):
    def test_ties_large_finite_and_chosen_outside_topk(self):
        for case in fixtures():
            if case.name == "nonfinite_window":
                continue
            for row, chosen in zip(case.rows, case.chosen):
                with self.subTest(case=case.name, chosen=chosen):
                    chosen_lp, top = reference(row, chosen, case.k)
                    self.assertTrue(math.isfinite(chosen_lp))
                    self.assertEqual(len(top), min(case.k, len(row)))
                    self.assertTrue(all(math.isfinite(value) for _, value in top))
                    if case.name == "ties_chosen_outside" and chosen == 129:
                        self.assertEqual([token for token, _ in top], [0, 1, 2, 70])
                        self.assertNotIn(chosen, [token for token, _ in top])
                    if case.name == "chosen_only":
                        self.assertEqual(top, [])
                    if case.name == "k_exceeds_vocab":
                        self.assertEqual([token for token, _ in top], [0, 1, 2])

    def test_nonfinite_reference_is_an_error_not_nan_wire(self):
        case = next(case for case in fixtures() if case.name == "nonfinite_window")
        for row, chosen in zip(case.rows, case.chosen):
            with self.assertRaisesRegex(ValueError, "nonfinite"):
                reference(row, chosen, case.k)


@unittest.skipUnless(os.environ.get("STRATA_M5_LOGPROB_GPU") == "1", "opt-in HIP LP fixture execution")
class EngineFixtures(unittest.TestCase):
    def test_host_and_device_records_match_independent_reference(self):
        if not BINARY.is_file() or not (MODEL / "config.json").is_file():
            self.skipTest("Mistral binary/checkpoint not available")
        cases = fixtures()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "lp-cases.bin"
            write_cases(path, cases)
            env = dict(os.environ, STRATA_M5_LOGPROB_CASES=str(path))
            rocm_lib = Path("/opt/rocm/core-7.14/lib")
            if rocm_lib.is_dir():
                env["LD_LIBRARY_PATH"] = str(rocm_lib) + os.pathsep + env.get("LD_LIBRARY_PATH", "")
            run = subprocess.run([str(BINARY), "--exl3", str(MODEL)], env=env,
                                 capture_output=True, text=True, timeout=180)
        self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
        records, errors = parse_output(run.stdout)
        for case in cases:
            for kind in ("host", "device"):
                name = f"{case.name}_{kind}"
                for row_index, (row, chosen) in enumerate(zip(case.rows, case.chosen)):
                    key = (name, row_index)
                    with self.subTest(case=name, row=row_index):
                        if case.name == "nonfinite_window":
                            self.assertNotIn(key, records)
                            self.assertIn(key, errors)
                            continue
                        self.assertIn(key, records, run.stdout + run.stderr)
                        actual_id, actual_chosen, actual_top = records[key]
                        expected_chosen, expected_top = reference(row, chosen, case.k)
                        self.assertEqual(actual_id, chosen)
                        self.assertTrue(math.isclose(actual_chosen, expected_chosen,
                                                    rel_tol=3e-12, abs_tol=2e-10),
                                        (actual_chosen, expected_chosen))
                        self.assertEqual([token for token, _ in actual_top],
                                         [token for token, _ in expected_top])
                        for (_, actual), (_, expected) in zip(actual_top, expected_top):
                            self.assertTrue(math.isclose(actual, expected, rel_tol=3e-12, abs_tol=2e-10),
                                            (actual, expected))
                        self.assertTrue(math.isfinite(actual_chosen))
                        self.assertTrue(all(math.isfinite(value) for _, value in actual_top))


if __name__ == "__main__":
    unittest.main()
