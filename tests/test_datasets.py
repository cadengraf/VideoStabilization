import tempfile
import unittest
import zipfile
from types import SimpleNamespace
from pathlib import Path
from unittest.mock import Mock, patch

from jetson_stabilizer import datasets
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

    def test_download_supports_gdown_without_remaining_ok(self):
        downloaded_dataset = Mock(
            categories=tuple(datasets.EXPECTED_CATEGORIES),
            unstable_videos=tuple(range(datasets.EXPECTED_PAIR_COUNT)),
        )
        download_folder = Mock(
            side_effect=[
                TypeError("download_folder() got an unexpected keyword argument 'remaining_ok'"),
                [],
            ]
        )
        fake_gdown = SimpleNamespace(download_folder=download_folder)
        with tempfile.TemporaryDirectory() as directory, patch.dict(
            "sys.modules", {"gdown": fake_gdown}
        ), patch.object(
            datasets, "DATASET_DIRECTORY", Path(directory)
        ), patch.object(
            datasets,
            "find_motionstab",
            side_effect=[None, downloaded_dataset],
        ):
            result = datasets.download_motionstab()

        self.assertIs(result, downloaded_dataset)
        self.assertEqual(download_folder.call_count, 2)
        self.assertIn("remaining_ok", download_folder.call_args_list[0].kwargs)
        self.assertNotIn("remaining_ok", download_folder.call_args_list[1].kwargs)

    def test_existing_official_archive_is_extracted_validated_and_removed(self):
        with tempfile.TemporaryDirectory() as directory:
            dataset_directory = Path(directory)
            download_directory = dataset_directory / "MotionStab"
            download_directory.mkdir()
            archive = download_directory / "MotionStab.zip"
            with zipfile.ZipFile(archive, "w") as compressed:
                for category in datasets.EXPECTED_CATEGORIES:
                    for video_index in range(44):
                        compressed.writestr(
                            f"MotionStab/{category}/{video_index}-unstab.mp4", b""
                        )
                        compressed.writestr(
                            f"MotionStab/{category}/{video_index}-stab.mp4", b""
                        )

            with patch.object(datasets, "DATASET_DIRECTORY", dataset_directory):
                result = datasets.download_motionstab()

            self.assertEqual(set(result.categories), datasets.EXPECTED_CATEGORIES)
            self.assertFalse(archive.exists())

    def test_archive_cannot_extract_outside_dataset_directory(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            archive = root / "unsafe.zip"
            with zipfile.ZipFile(archive, "w") as compressed:
                compressed.writestr("../outside.txt", b"unsafe")

            with self.assertRaisesRegex(SystemExit, "Unsafe path"):
                datasets._extract_archive(archive, root / "dataset")
            self.assertFalse((root / "outside.txt").exists())


if __name__ == "__main__":
    unittest.main()
