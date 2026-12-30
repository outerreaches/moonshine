#!/usr/bin/env python3
"""Unit tests for tools/ling33_pack.py (FP8 E4M3FN LUT, MXFP4 quantization, LING33PACK container).
Zero external dependencies (works with pure Python stdlib as well as NumPy)."""

import hashlib
import math
import random
import struct
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import ling33_pack as lp  # noqa: E402


class Ling33PackTest(unittest.TestCase):
    def test_fp8_e4m3_lut_key_values(self):
        self.assertEqual(lp.FP8_E4M3_LUT_LIST[0x00], 0.0)
        self.assertEqual(lp.FP8_E4M3_LUT_LIST[0x80], 0.0)
        self.assertAlmostEqual(lp.FP8_E4M3_LUT_LIST[0x38], 1.0, places=6)    # exp=7, mant=0
        self.assertAlmostEqual(lp.FP8_E4M3_LUT_LIST[0xB8], -1.0, places=6)
        self.assertAlmostEqual(lp.FP8_E4M3_LUT_LIST[0x7E], 448.0, places=6)  # max finite
        self.assertAlmostEqual(lp.FP8_E4M3_LUT_LIST[0xFE], -448.0, places=6)
        self.assertTrue(math.isnan(lp.FP8_E4M3_LUT_LIST[0x7F]))
        self.assertTrue(math.isnan(lp.FP8_E4M3_LUT_LIST[0xFF]))

    def test_fp8_to_mxfp4_roundtrip_accuracy_and_rejects_nan(self):
        rng = random.Random(42)
        valid = [c for c in range(256) if (c & 0x7F) != 0x7F]
        w_bytes = bytearray(rng.choice(valid) for _ in range(128 * 128))
        sc_val = 0.0175
        sc_bytes = struct.pack("<f", sc_val)

        qbytes = lp.fp8_block128_to_mxfp4_bytes(w_bytes, sc_bytes, 128, 128)
        self.assertEqual(len(qbytes), (128 * 128 // 32) * 17)

        # Decode MXFP4 and verify strong cosine similarity vs FP8 reference
        dot = na = nb = 0.0
        for blk in range(128 * 128 // 32):
            off = blk * 17
            e8m0 = qbytes[off]
            scale = math.ldexp(1.0, e8m0 - 127) if e8m0 > 0 else 0.0
            for j in range(16):
                pk = qbytes[off + 1 + j]
                for sub, code in ((j, pk & 0x0F), (16 + j, (pk >> 4) & 0x0F)):
                    ref = lp.FP8_E4M3_LUT_LIST[w_bytes[blk * 32 + sub]] * sc_val
                    mag = lp.MXFP4_MAGS_LIST[code & 0x07]
                    rec = (-mag if (code & 0x08) else mag) * scale
                    dot += ref * rec
                    na += ref * ref
                    nb += rec * rec
        cos = dot / (math.sqrt(na) * math.sqrt(nb))
        self.assertGreater(cos, 0.99)

        # NaN FP8 code must fail closed
        bad_w = bytearray(w_bytes)
        bad_w[0] = 0x7F
        with self.assertRaises(ValueError):
            lp.fp8_block128_to_mxfp4_bytes(bad_w, sc_bytes, 128, 128)

    def test_write_pack_file_alignment_and_sha256(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "sample.ling33"
            payload = struct.pack("<1024H", *range(1024))
            total, sha = lp.write_pack_file(
                p,
                role=lp.ROLE_STATIC,
                flags=lp.FLAG_STATIC_FP8,
                entries=[("model.norm.weight", lp.DTYPE_BF16, (1024,), payload)],
            )
            self.assertEqual(total, 8192)
            self.assertEqual(p.stat().st_size, 8192)
            self.assertEqual(hashlib.sha256(p.read_bytes()).hexdigest(), sha)
            raw = p.read_bytes()
            magic, ver, role, tc, flags, doff, tot = struct.unpack("<8sIIIIQQ", raw[:40])
            self.assertEqual(magic, b"LNG33PK1")
            self.assertEqual(ver, 1)
            self.assertEqual(role, lp.ROLE_STATIC)
            self.assertEqual(tc, 1)
            self.assertEqual(doff, 4096)
            self.assertEqual(tot, 8192)
            self.assertEqual(raw[4096 : 4096 + len(payload)], payload)

    def test_kld_eval_rejects_mismatched_prompt_file_count(self):
        import importlib.util
        import stat
        if importlib.util.find_spec("numpy") is None:
            self.skipTest("numpy not installed")
        import ling33_kld_eval as ke

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            fake_bench = td_p / "fake_bench.sh"
            fake_bench.write_text(
                "#!/bin/sh\n"
                "while [ $# -gt 0 ]; do\n"
                "  if [ \"$1\" = \"--kld-out-dir\" ]; then out=\"$2\"; shift 2; else shift; fi\n"
                "done\n"
                "python3 -c 'import sys, pathlib; d=pathlib.Path(sys.argv[1]); "
                "[ (d/f\"prompt_{i:03d}.bin\").write_bytes(b\"\\x00\"*(157184*4)) for i in range(3) ]' \"$out\"\n"
            )
            fake_bench.chmod(fake_bench.stat().st_mode | stat.S_IEXEC)
            prompts = td_p / "prompts.txt"
            prompts.write_text("first\nsecond\n")
            with self.assertRaisesRegex(RuntimeError, "expected 2 prompt logit files.*found 3"):
                ke.run_batch_logits(fake_bench, td_p, prompts, 16, 1024, td_p / "out", 2)

    def test_kld_eval_rejects_nan_and_extra_trailing_byte(self):
        import importlib.util
        import stat
        if importlib.util.find_spec("numpy") is None:
            self.skipTest("numpy not installed")
        import numpy as np
        import ling33_kld_eval as ke

        zeros = np.zeros(157184, dtype=np.float32)
        bad = zeros.copy()
        bad[17] = np.float32("nan")
        with self.assertRaises(ValueError):
            ke.compute_metrics(zeros, bad)

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            prompts = td_p / "prompts.txt"
            prompts.write_text("one\n")

            nan_bench = td_p / "nan_bench.sh"
            nan_bench.write_text(
                "#!/bin/sh\n"
                "while [ $# -gt 0 ]; do\n"
                "  if [ \"$1\" = \"--kld-out-dir\" ]; then out=\"$2\"; shift 2; else shift; fi\n"
                "done\n"
                "python3 -c 'import sys, struct, pathlib; d=pathlib.Path(sys.argv[1]); "
                "b=bytearray(157184*4); b[0:4]=struct.pack(\"<f\", float(\"nan\")); "
                "(d/\"prompt_000.bin\").write_bytes(b)' \"$out\"\n"
            )
            nan_bench.chmod(nan_bench.stat().st_mode | stat.S_IEXEC)
            with self.assertRaisesRegex(RuntimeError, "non-finite logits"):
                ke.run_batch_logits(nan_bench, td_p, prompts, 16, 1024, td_p / "out_nan", 1)

            extra_bench = td_p / "extra_bench.sh"
            extra_bench.write_text(
                "#!/bin/sh\n"
                "while [ $# -gt 0 ]; do\n"
                "  if [ \"$1\" = \"--kld-out-dir\" ]; then out=\"$2\"; shift 2; else shift; fi\n"
                "done\n"
                "python3 -c 'import sys, pathlib; d=pathlib.Path(sys.argv[1]); "
                "(d/\"prompt_000.bin\").write_bytes(b\"\\x00\"*(157184*4 + 1))' \"$out\"\n"
            )
            extra_bench.chmod(extra_bench.stat().st_mode | stat.S_IEXEC)
            with self.assertRaisesRegex(RuntimeError, "unexpected logit file length"):
                ke.run_batch_logits(extra_bench, td_p, prompts, 16, 1024, td_p / "out_extra", 1)


if __name__ == "__main__":
    unittest.main()
