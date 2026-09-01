import tempfile
import unittest
from pathlib import Path

from jetson_stabilizer.workflows import load_application_config


class WorkflowTests(unittest.TestCase):
    def test_application_paths_are_resolved_from_the_config_directory(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config_path = root / "config.yaml"
            config_path.write_text(
                """
capture:
  source: videos/input.mp4
runtime:
  output: outputs/stabilized.mp4
  metrics_csv: outputs/metrics.csv
""".lstrip(),
                encoding="utf-8",
            )

            loaded_path, config = load_application_config(config_path)

            self.assertEqual(loaded_path, config_path.resolve())
            self.assertEqual(
                config.capture.source,
                str((root / "videos/input.mp4").resolve()),
            )
            self.assertEqual(
                config.runtime.output,
                str((root / "outputs/stabilized.mp4").resolve()),
            )
            self.assertEqual(
                config.runtime.metrics_csv,
                str((root / "outputs/metrics.csv").resolve()),
            )

    def test_camera_index_is_not_treated_as_a_file(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config_path = root / "config.yaml"
            config_path.write_text(
                """
capture:
  source: 0
runtime:
  output: ""
  metrics_csv: ""
""".lstrip(),
                encoding="utf-8",
            )
            _, config = load_application_config(config_path)
            self.assertEqual(config.capture.source, "0")
            self.assertEqual(config.runtime.output, "")


if __name__ == "__main__":
    unittest.main()
