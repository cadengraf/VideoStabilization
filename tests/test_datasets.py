import tempfile
import unittest
from pathlib import Path

from jetson_stabilizer.datasets import inspect_motionstab


class MotionStabDatasetTests(unittest.TestCase):
    def test_accepts_paired_dataset_and_selects_canonical_workload(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            regular = root / "Regular"
            regular.mkdir()
            (regular / "0-unstab.mp4").touch()
            (regular / "0-stab.mp4").touch()
            dataset = inspect_motionstab(root)
        self.assertIsNotNone(dataset)
        self.assertEqual(dataset.workload_video.name, "0-unstab.mp4")

    def test_rejects_missing_reference_video(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            category = root / "Crowd"
            category.mkdir()
            (category / "0-unstab.mp4").touch()
            self.assertIsNone(inspect_motionstab(root))


if __name__ == "__main__":
    unittest.main()
