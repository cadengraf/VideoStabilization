"""Discovery, validation, and download support for public benchmark datasets."""

from __future__ import annotations

import shutil
import zipfile
from dataclasses import dataclass
from pathlib import Path

from .workflows import REPO_ROOT


DATASET_DIRECTORY = REPO_ROOT / "datasets"
MOTIONSTAB_URL = (
    "https://drive.google.com/drive/folders/"
    "1zKK6Ffp8TKbMptx4kyCuHNPr3JBQND5R?usp=drive_link"
)
EXPECTED_CATEGORIES = {"Crowd", "Parallax", "QuickRotation", "Regular", "Zooming"}
EXPECTED_PAIR_COUNT = 220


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
    # Also tolerate an extra directory level introduced by an archive or a
    # user's manual extraction.
    candidates = sorted(
        {video.parent.parent for video in DATASET_DIRECTORY.rglob("*-unstab.mp4")}
    )
    for candidate in candidates:
        dataset = inspect_motionstab(candidate)
        if dataset is not None:
            return dataset
    return None


def _validate_motionstab(dataset: MotionStabDataset) -> None:
    missing_categories = EXPECTED_CATEGORIES - set(dataset.categories)
    if missing_categories:
        missing = ", ".join(sorted(missing_categories))
        raise SystemExit(f"MotionStab is incomplete; missing categories: {missing}")
    if len(dataset.unstable_videos) != EXPECTED_PAIR_COUNT:
        raise SystemExit(
            "MotionStab is incomplete; found "
            f"{len(dataset.unstable_videos)} of {EXPECTED_PAIR_COUNT} paired videos."
        )


def require_motionstab() -> MotionStabDataset:
    dataset = find_motionstab()
    if dataset is None:
        raise SystemExit(
            "MotionStab is not installed. Run 'python3 dataset.py' once, then "
            "run 'python3 benchmark.py'."
        )
    _validate_motionstab(dataset)
    print(
        f"MotionStab: {len(dataset.unstable_videos)} paired videos across "
        f"{len(dataset.categories)} categories\nDataset: {dataset.root}",
        flush=True,
    )
    return dataset


def _extract_archive(archive: Path, destination: Path) -> None:
    """Extract an official archive without permitting paths outside destination."""
    destination.mkdir(parents=True, exist_ok=True)
    destination_root = destination.resolve()
    try:
        with zipfile.ZipFile(archive) as compressed:
            members = compressed.infolist()
            for member in members:
                extracted_path = (destination / member.filename).resolve()
                if not extracted_path.is_relative_to(destination_root):
                    raise SystemExit(f"Unsafe path in dataset archive: {member.filename}")
            required_bytes = sum(member.file_size for member in members)
            free_bytes = shutil.disk_usage(destination).free
            if free_bytes < required_bytes:
                required_gib = required_bytes / (1024**3)
                free_gib = free_bytes / (1024**3)
                raise SystemExit(
                    "Not enough free space to extract MotionStab: "
                    f"approximately {required_gib:.1f} GiB required, "
                    f"{free_gib:.1f} GiB available. The downloaded archive was kept."
                )
            print(f"Extracting {archive.name} (this can take several minutes)...", flush=True)
            compressed.extractall(destination)
    except zipfile.BadZipFile as error:
        raise SystemExit(
            f"The downloaded archive is incomplete or corrupt: {archive}"
        ) from error


def download_motionstab() -> MotionStabDataset:
    existing = find_motionstab()
    if existing is not None:
        try:
            _validate_motionstab(existing)
            return existing
        except SystemExit:
            # A previous extraction may have been interrupted. Keep going when
            # its archive is available so extraction can resume.
            pass
    DATASET_DIRECTORY.mkdir(parents=True, exist_ok=True)
    download_directory = DATASET_DIRECTORY / "MotionStab"
    archives = tuple(sorted(download_directory.rglob("*.zip")))
    if not archives:
        try:
            import gdown
        except ImportError as error:
            raise SystemExit("Run 'make setup' before downloading the dataset.") from error
        print("Downloading the official NNDVS MotionStab dataset from Google Drive...")
        download_options = {
            "url": MOTIONSTAB_URL,
            "output": str(download_directory),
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
        archives = tuple(sorted(download_directory.rglob("*.zip")))
    for archive in archives:
        _extract_archive(archive, download_directory)
    dataset = find_motionstab()
    if dataset is None:
        raise SystemExit(
            "Download finished but no complete MotionStab layout was found. "
            "See datasets/README.md."
        )
    _validate_motionstab(dataset)
    for archive in archives:
        try:
            archive.unlink()
            print(f"Validated dataset; removed downloaded archive {archive.name}.")
        except OSError as error:
            print(f"Warning: could not remove {archive}: {error}")
    return dataset
