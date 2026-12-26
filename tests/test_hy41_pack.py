#!/usr/bin/env python3
"""Unit tests for tools/hy41_pack.py (HY41PACK writer, Q8_0 Engram, PCG64 multipliers)."""

import json
import struct
import tempfile
import unittest
from pathlib import Path

import numpy as np

import sys

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "tools"))
import hy41_pack  # noqa: E402


class Hy41PackTest(unittest.TestCase):
    def test_pcg64_multipliers_deterministic_and_odd(self) -> None:
        m1 = hy41_pack.compute_engram_multipliers(120832, seed=0)
        m2 = hy41_pack.compute_engram_multipliers(120832, seed=0)
        self.assertEqual(m1, m2)
        self.assertEqual(len(m1), 4)
        for row in m1:
            self.assertEqual(len(row), 3)
            for v in row:
                self.assertEqual(v & 1, 1)
                self.assertGreater(v, 0)
                self.assertLess(v * 120832, (1 << 63) - 1)
        # Distinct layers (1-based 2, 12, 22, 32) must produce distinct multipliers
        self.assertEqual(len({tuple(r) for r in m1}), 4)

    def test_q8_0_roundtrip_accuracy(self) -> None:
        rng = np.random.default_rng(42)
        x = rng.uniform(-2.0, 2.0, size=(8, 96)).astype(np.float32)
        raw = hy41_pack.f32_to_q8_0_bytes(x)
        self.assertEqual(len(raw), 8 * 102)
        # Dequantize back and check max abs error
        arr = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 34)
        scales = arr[:, :2].copy().view(np.float16).astype(np.float32)
        quants = arr[:, 2:].view(np.int8).astype(np.float32)
        deq = (scales * quants).reshape(8, 96)
        max_err = float(np.max(np.abs(deq - x)))
        self.assertLess(max_err, 0.02)

    def test_pack_writer_alignment_and_header(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "mini.hy41"
            planned = [
                ("a.bf16", hy41_pack.DTYPE_BF16, (4, 16)),
                ("b.i32", hy41_pack.DTYPE_I32, (2, 8)),
                ("c.q8", hy41_pack.DTYPE_Q8_0, (3, 96)),
            ]
            w = hy41_pack.Hy41PackWriter(p, hy41_pack.ROLE_STATIC, hy41_pack.FLAG_INT4_EXPERTS, planned)
            w.write_tensor_bytes("a.bf16", b"\x11" * (4 * 16 * 2))
            w.write_tensor_bytes("b.i32", b"\x22" * (2 * 8 * 4))
            w.write_tensor_bytes("c.q8", b"\x33" * (3 * 102))
            w.finalize()

            blob = p.read_bytes()
            magic, ver, role, n_t, flags, data_off, tot_b = struct.unpack_from("<8sIIIIQQ", blob, 0)
            self.assertEqual(magic, hy41_pack.PACK_MAGIC)
            self.assertEqual(ver, 1)
            self.assertEqual(role, hy41_pack.ROLE_STATIC)
            self.assertEqual(n_t, 3)
            self.assertEqual(flags, hy41_pack.FLAG_INT4_EXPERTS)
            self.assertEqual(data_off % 4096, 0)
            self.assertEqual(tot_b, len(blob))
            # Check entry 2 payload offset and contents
            ent_size = hy41_pack.PACK_NAME_MAX + 64
            name_raw, dt, nd, s0, s1, s2, s3, off, nb, _ = struct.unpack_from(
                f"<{hy41_pack.PACK_NAME_MAX}sII4QQQQ", blob, 64 + 2 * ent_size
            )
            self.assertEqual(name_raw.split(b"\x00", 1)[0], b"c.q8")
            self.assertEqual(dt, hy41_pack.DTYPE_Q8_0)
            self.assertEqual((nd, s0, s1, s2, s3), (2, 3, 96, 0, 0))
            self.assertEqual(off % 4096, 0)
            self.assertEqual(nb, 306)
            self.assertEqual(blob[off : off + nb], b"\x33" * 306)


if __name__ == "__main__":
    unittest.main()
