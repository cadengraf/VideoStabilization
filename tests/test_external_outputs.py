import json
import tempfile
import unittest
from pathlib import Path

from jetson_stabilizer.benchmarking.import_external_outputs import (
    validate_method_directory,
)


class ExternalOutputTests(unittest.TestCase):
    def test_requires_complete_provenance(self):
        with tempfile.TemporaryDirectory() as directory:
            method = Path(directory) / "official-method"
            method.mkdir()
            (method / "provenance.json").write_text(
                json.dumps(
                    {"paper": "A Paper", "source": "https://example.org", "version": "abc123"}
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
