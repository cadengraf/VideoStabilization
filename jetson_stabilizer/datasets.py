"""Discovery, validation, and download support for public benchmark datasets."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .workflows import REPO_ROOT


DATASET_DIRECTORY = REPO_ROOT / "datasets"
MOTIONSTAB_URL = (
    "https://drive.google.com/drive/folders/"
    "1zKK6Ffp8TKbMptx4kyCuHNPr3JBQND5R?usp=drive_link"
)
EXPECTED_CATEGORIES = {"Crowd", "Parallax", "QuickRotation", "Regular", "Zooming"}


@dataclass(frozen=True)
class MotionStabDataset:
    root: Path
    unstable_videos: tuple[Path, ...]
    reference_videos: tuple[Path, ...]
    categories: tuple[str, ...]

    @property
    def workload_video(self) -> Path:
        preferred = self.root / "Regular" / "0-unstab.mp4"
        return preferred if preferred.is_file() else self.unstable_videos[0]


def inspect_motionstab(root: Path) -> MotionStabDataset | None:
    if not root.is_dir():
        return None
    unstable = tuple(sorted(root.glob("*/*-unstab.mp4")))
    if not unstable:
        return None
    references = tuple(
        video.with_name(video.name.replace("-unstab.mp4", "-stab.mp4"))
        for video in unstable
    )
    if not all(path.is_file() for path in references):
        return None
    categories = tuple(sorted({video.parent.name for video in unstable}))
    return MotionStabDataset(root.resolve(), unstable, references, categories)


def find_motionstab() -> MotionStabDataset | None:
    candidates = (
        DATASET_DIRECTORY / "MotionStab",
        DATASET_DIRECTORY / "MotionStab" / "MotionStab",
        DATASET_DIRECTORY,
    )
    for candidate in candidates:
        dataset = inspect_motionstab(candidate)
        if dataset is not None:
            return dataset
    for candidate in sorted(DATASET_DIRECTORY.glob("*/*")):
        dataset = inspect_motionstab(candidate)
        if dataset is not None:
            return dataset
    return None


def require_motionstab() -> MotionStabDataset:
    dataset = find_motionstab()
    if dataset is None:
        raise SystemExit(
            "MotionStab is not installed. Run 'python3 dataset.py' once, then "
            "run 'python3 benchmark.py'."
        )
    missing_categories = EXPECTED_CATEGORIES - set(dataset.categories)
    if missing_categories:
        missing = ", ".join(sorted(missing_categories))
        raise SystemExit(f"MotionStab is incomplete; missing categories: {missing}")
    print(
        f"MotionStab: {len(dataset.unstable_videos)} paired videos across "
        f"{len(dataset.categories)} categories\nDataset: {dataset.root}",
        flush=True,
    )
    return dataset


def download_motionstab() -> MotionStabDataset:
    existing = find_motionstab()
    if existing is not None:
        return existing
    try:
        import gdown
    except ImportError as error:
        raise SystemExit("Run 'make setup' before downloading the dataset.") from error
    DATASET_DIRECTORY.mkdir(parents=True, exist_ok=True)
    print("Downloading the official NNDVS MotionStab dataset from Google Drive...")
    download_options = {
        "url": MOTIONSTAB_URL,
        "output": str(DATASET_DIRECTORY / "MotionStab"),
        "quiet": False,
    }
    try:
        # gdown 5.x needs this for folders containing more than 50 files.
        gdown.download_folder(**download_options, remaining_ok=True)
    except TypeError as error:
        # gdown 6.x removed ``remaining_ok`` and handles large folders itself.
        if "remaining_ok" not in str(error):
            raise
        gdown.download_folder(**download_options)
    dataset = find_motionstab()
    if dataset is None:
        raise SystemExit(
            "Download finished but no complete MotionStab layout was found. "
            "See datasets/README.md."
        )
    return dataset
