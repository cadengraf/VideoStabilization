import json
import tempfile
import unittest
from pathlib import Path

from jetson_stabilizer.benchmarking.import_external_outputs import (
    validate_method_directory,
)
from jetson_stabilizer.benchmarking.run_nndvs_baseline import (
    causal_window_batch,
    causal_windows,
    valid_output_ratio,
)
import numpy as np


class ExternalOutputTests(unittest.TestCase):
    def test_nndvs_validity_uses_exact_remap_domain(self):
        warp = np.zeros((20, 100, 2), dtype=np.float32)
        self.assertEqual(valid_output_ratio(warp), 1.0)
        warp[..., 0] = 10.0
        self.assertAlmostEqual(valid_output_ratio(warp), 0.9)

    def test_nndvs_windows_match_upstream_channel_order(self):
        flows = np.arange(5 * 2 * 3 * 2, dtype=np.float32).reshape(5, 2, 3, 2)
        windows = causal_windows(flows, radius=1)
        self.assertEqual(windows.shape, (4, 4, 2, 3))
        np.testing.assert_array_equal(windows[0, 0], flows[0, :, :, 0])
        np.testing.assert_array_equal(windows[0, 1], flows[0, :, :, 1])
        np.testing.assert_array_equal(windows[0, 2], flows[1, :, :, 0])
        np.testing.assert_array_equal(windows[0, 3], flows[1, :, :, 1])
        np.testing.assert_array_equal(
            causal_window_batch(flows, 0, len(windows), radius=1), windows
        )

    def test_requires_complete_provenance(self):
        with tempfile.TemporaryDirectory() as directory:
            method = Path(directory) / "official-method"
            method.mkdir()
            (method / "provenance.json").write_text(
                json.dumps(
                    {
                        "paper": "A Paper",
                        "source": "https://example.org",
                        "version": "abc123",
                        "runner": "official code",
                        "parameters": {},
                    }
                ),
                encoding="utf-8",
            )
            name, provenance = validate_method_directory(method)
        self.assertEqual(name, "official-method")
        self.assertEqual(provenance["version"], "abc123")

    def test_rejects_untraceable_outputs(self):
        with tempfile.TemporaryDirectory() as directory:
            method = Path(directory) / "method"
            method.mkdir()
            with self.assertRaises(ValueError):
                validate_method_directory(method)


if __name__ == "__main__":
    unittest.main()
