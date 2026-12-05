from contextlib import redirect_stderr
import io
import hashlib
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from fp8_reference import exact_linear
from f32_reference import main
from reference_loading import map_resident_ple


class FP8ReferenceTests(unittest.TestCase):
    def test_block_scales_remain_aligned_and_do_not_round_to_bf16(self):
        raw = torch.tensor([[1.125, 3.5, -2., 4.], [1., 2., 3., 4.]], dtype=torch.float8_e4m3fn)
        scales = torch.tensor([[0.000400543212890625, 0.000598907470703125]], dtype=torch.float32)
        states = torch.tensor([[1., 2., 3., 4.]])
        expected_weight = raw.float() * torch.tensor([[scales[0, 0], scales[0, 0],
                                                      scales[0, 1], scales[0, 1]]])
        expected = torch.nn.functional.linear(states, expected_weight)
        result = exact_linear(SimpleNamespace(block_size=(2, 2)), states, raw, scales)
        torch.testing.assert_close(result, expected, rtol=0, atol=0)

    def test_wrong_scale_geometry_cannot_be_used(self):
        with self.assertRaises(ValueError):
            exact_linear(SimpleNamespace(block_size=(2, 2)), torch.ones(1, 4),
                         torch.ones(2, 4).to(torch.float8_e4m3fn), torch.ones(2, 2))

    def test_invalid_sequence_files_are_rejected_before_loading_weights(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "sequences.json"
            arguments = ["reference", "--model", "unused", "--helpers", "unused",
                         "--output", str(Path(directory) / "report.json"),
                         "--logits", str(Path(directory) / "logits.f32"),
                         "--input-sequences", str(path)]
            for sequences in ([[True]], [[-1]], [[1] * 129], [[1]] * 5):
                with self.subTest(sequences=sequences):
                    path.write_text(json.dumps(sequences))
                    with patch("sys.argv", arguments), redirect_stderr(io.StringIO()) as errors:
                        with self.assertRaises(SystemExit) as raised:
                            main()
                    self.assertEqual(raised.exception.code, 2)
                    self.assertIn("teacher-forced IDs", errors.getvalue())
                    self.assertFalse((Path(directory) / "report.json").exists())

    def test_bundled_loader_preserves_verified_bf16_ple_values(self):
        embedding = torch.nn.Embedding(4, 2, dtype=torch.bfloat16)
        values = torch.arange(8, dtype=torch.bfloat16).reshape(4, 2)
        embedding.weight = torch.nn.Parameter(values.clone(), requires_grad=False)
        model = SimpleNamespace(
            config=SimpleNamespace(text_config=SimpleNamespace(ple_layer_ids=[1])),
            model=SimpleNamespace(language_model=SimpleNamespace(
                layers=[SimpleNamespace(ple=SimpleNamespace(
                    ple_embedding=SimpleNamespace(ngram_embedding=embedding)))])))
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            raw = values.view(torch.uint8).numpy().tobytes()
            path = root / "ple.bin"
            path.write_bytes(raw)
            manifest = {"status": "verified", "file": path.name, "bytes": len(raw),
                        "sha256": hashlib.sha256(raw).hexdigest(),
                        "mtime_ns": path.stat().st_mtime_ns}
            (root / "manifest.json").write_text(json.dumps(manifest))
            result = map_resident_ple(model, root)
            self.assertEqual(result["sha256"], manifest["sha256"])
            torch.testing.assert_close(embedding.weight, values, rtol=0, atol=0)
            manifest["sha256"] = "0" * 64
            (root / "manifest.json").write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, "differs"):
                map_resident_ple(model, root)


if __name__ == "__main__":
    unittest.main()
