"""CPU reference checks and CLI tests. No CUDA code runs here."""
import contextlib
import io
import json
from pathlib import Path
import random
import sys
import tempfile
import unittest
from unittest.mock import patch, MagicMock

import run


def radix(ids, keys, k):
    # Same 11/11/10-bit partition and low-index threshold ties as the GPU.
    bucket = ids
    winners = []
    for shift, mask in ((21, 2047), (10, 2047), (0, 1023)):
        hist = [0] * (mask + 1)
        for i in bucket:
            hist[(keys[i] >> shift) & mask] += 1
        rank = k - len(winners)
        for j in range(mask, -1, -1):
            if rank <= hist[j]:
                break
            rank -= hist[j]
        winners.extend(i for i in bucket if ((keys[i] >> shift) & mask) > j)
        bucket = [i for i in bucket if ((keys[i] >> shift) & mask) == j]
        if len(bucket) == rank:
            break
    return sorted(winners + bucket[:rank])


class Host(unittest.TestCase):
    def test_radix(self):
        rng = random.Random(86)
        for n in (1025, 65535, 65536, 65537, 248320):
            keys = [rng.getrandbits(32) if i % 37 else 0xfffffff0 for i in range(n)]
            reference = sorted(range(n), key=lambda i: -keys[i])
            for k in (1, 20, 64):
                ids = range(n)
                if n > 65536:
                    step = (n + 63) // 64
                    ids = [i for start in range(0, n, step) for i in radix(ids[start:start+step], keys, k)]
                self.assertEqual(radix(ids, keys, k), sorted(reference[:k]))
        self.assertEqual(radix(range(8192), [17]*8192, 2048), list(range(2048)))

    def test_scales_and_nibbles(self):
        rng = random.Random(3090)
        for _ in range(256):
            scales = [rng.randrange(-32, 32) for _ in range(8)]
            lo = sum(((s+32) & 15) << (4*i) for i, s in enumerate(scales))
            hi = sum(((s+32) >> 4) << (2*i) for i, s in enumerate(scales))
            for i, s in enumerate(scales):
                self.assertEqual(((lo >> (4*i)) & 15) + (((hi >> (2*i)) & 3) << 4) - 32, s)
            row = [rng.randrange(16) for _ in range(32)]
            qs = [row[i] | (row[i+16] << 4) for i in range(16)]
            for lane in range(4):
                chunk = qs[4*lane:4*lane+4]
                self.assertEqual([v & 15 for v in chunk], row[4*lane:4*lane+4])
                self.assertEqual([v >> 4 for v in chunk], row[16+4*lane:20+4*lane])

    def test_moe_writeback(self):
        slots = 3
        rows = 48
        entries = [2, 7, 3, 8, 4]
        writes = []
        for base in range(0, rows, 16):
            for lane in range(32):
                for j in range(4):
                    row = base + lane//4 + (j//2)*8
                    col = 2*(lane % 4) + j % 2
                    if col < len(entries):
                        token, slot = divmod(entries[col], slots)
                        writes.append(token*rows*slots + slot*rows + row)
        self.assertEqual(sorted(writes), sorted(e*rows+r for e in entries for r in range(rows)))
        for units in (4, 5, 8, 16, 23):
            self.assertEqual(sorted(i for w in range(4) for i in range(w, units, 4)), list(range(units)))

    def test_missing_tools(self):
        with patch.object(run.shutil, "which", return_value=None):
            with self.assertRaisesRegex(SystemExit, "cmake, nvcc"):
                run.preflight()

    def test_build_flags(self):
        for windows in (True, False):
            with patch.object(run, "WIN", windows), patch.object(run.subprocess, "run") as call:
                run.build(4)
                args = call.call_args_list[0].args[0]
                self.assertIn("Visual Studio 17 2022" if windows else "Ninja", args)
                self.assertIn("-DCMAKE_CUDA_ARCHITECTURES=86", args)
                self.assertIn("test-backend-ops", call.call_args.args[0])

    def test_compare_mock(self):
        # Stub both the transport and process. No network or model is needed.
        modes = []
        def launch(cmd, env, stdout, **_):
            self.assertIn("ngram-simple,draft-dflash2", cmd)
            self.assertEqual(cmd[cmd.index("--temp")+1], "1.0")
            modes.append(env["GGML_CUDA_RTX3090"])
            if modes[-1] == "1":
                stdout.write((run.TRACE + "mmq\n").encode())
            proc = MagicMock()
            proc.poll.return_value = None
            return proc

        def reply(port, path, payload=None):
            if path == "/health":
                return {"status": "ok"}
            self.assertEqual((payload["temperature"], payload["top_k"], payload["top_p"]), (1., 20, .95))
            self.assertFalse(payload["cache_prompt"])
            return {"timings": dict(predicted_n=256, prompt_n=42, prompt_per_second=1, predicted_per_second=2)}

        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as tmp, contextlib.ExitStack() as stack:
            stack.enter_context(patch.object(run, "BUILD", Path(tmp)))
            stack.enter_context(patch.object(run, "binary", return_value="stub"))
            stack.enter_context(patch.object(run, "request", side_effect=reply))
            stack.enter_context(patch.object(run.socket, "socket"))
            stack.enter_context(patch.object(run.subprocess, "Popen", side_effect=launch))
            stack.enter_context(patch.object(sys, "argv", ["run.py", "compare", "--model", __file__, "--draft", __file__]))
            out = stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
            stack.enter_context(contextlib.redirect_stderr(io.StringIO()))
            run.main()
            result = json.loads(out.getvalue())
            self.assertEqual(modes, ["0", "1"])
            self.assertEqual(result["ratio"], 1)
            self.assertEqual(len(result["candidate"]["samples"]), 5)


if __name__ == "__main__":
    unittest.main()
