import tempfile
import unittest
from pathlib import Path

from jetson_stabilizer.datasets import inspect_deepstab


class DeepStabDatasetTests(unittest.TestCase):
    def test_discovers_sixty_synchronized_pairs_without_using_extra_videos(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            unstable = root / "DeepStab" / "unstable"
            stable = root / "DeepStab" / "stable_60"
            unstable.mkdir(parents=True)
            stable.mkdir(parents=True)
            for index in range(60):
                (unstable / f"{index:02d}.avi").touch()
                (stable / f"{index:02d}.avi").touch()
            (stable / "unpaired.avi").touch()

            dataset = inspect_deepstab(root)

            self.assertIsNotNone(dataset)
            self.assertEqual(len(dataset.pairs), 60)
            self.assertEqual(dataset.pairs[0][0].stem, dataset.pairs[0][1].stem)
            self.assertTrue(all("stable_60" in str(pair[1]) for pair in dataset.pairs))

    def test_rejects_layout_without_matching_stems(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "unstable").mkdir()
            (root / "stable").mkdir()
            (root / "unstable" / "a.avi").touch()
            (root / "stable" / "b.avi").touch()
            self.assertIsNone(inspect_deepstab(root))

    def test_uses_published_pairs_one_through_sixty_when_archive_has_sixty_one(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            unstable = root / "unstable"
            stable = root / "stable"
            unstable.mkdir()
            stable.mkdir()
            for index in range(1, 62):
                (unstable / f"{index}.avi").touch()
                (stable / f"{index}.avi").touch()

            dataset = inspect_deepstab(root)

            self.assertIsNotNone(dataset)
            self.assertEqual(len(dataset.pairs), 60)
            self.assertEqual(dataset.pairs[0][0].stem, "1")
            self.assertEqual(dataset.pairs[-1][0].stem, "60")


if __name__ == "__main__":
    unittest.main()
