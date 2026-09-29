"""Discovery, validation, and download support for public benchmark datasets."""

from __future__ import annotations

import shutil
import urllib.request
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
DEEPSTAB_URL = "https://cg.cs.tsinghua.edu.cn/download/DeepStab.zip"
DEEPSTAB_EXPECTED_PAIR_COUNT = 60
VIDEO_SUFFIXES = {".avi", ".mp4", ".mov", ".mkv", ".m4v"}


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


@dataclass(frozen=True)
class DeepStabDataset:
    root: Path
    pairs: tuple[tuple[Path, Path], ...]

    @property
    def unstable_videos(self) -> tuple[Path, ...]:
        return tuple(pair[0] for pair in self.pairs)

    @property
    def reference_videos(self) -> tuple[Path, ...]:
        return tuple(pair[1] for pair in self.pairs)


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
        Path.home() / "Downloads" / "MotionStab" / "MotionStab",
        Path.home() / "Downloads" / "MotionStab",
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


def _video_files(directory: Path) -> tuple[Path, ...]:
    return tuple(
        sorted(
            path
            for path in directory.rglob("*")
            if path.is_file() and path.suffix.lower() in VIDEO_SUFFIXES
        )
    )


def inspect_deepstab(root: Path) -> DeepStabDataset | None:
    """Discover the official 60 synchronized unstable/stable video pairs."""
    if not root.is_dir():
        return None
    directories = tuple(path for path in root.rglob("*") if path.is_dir())
    unstable_directories = tuple(
        path for path in directories if "unstab" in path.name.lower()
    )
    stable_directories = tuple(
        path
        for path in directories
        if (
            ("stable" in path.name.lower() or path.name.lower().startswith("stab"))
            and "unstab" not in path.name.lower()
            and path.name.casefold() != "deepstab"
        )
    )
    best: tuple[tuple[Path, Path], ...] = ()
    for unstable_directory in unstable_directories:
        unstable = _video_files(unstable_directory)
        if not unstable:
            continue
        unstable_by_stem = {path.stem.casefold(): path for path in unstable}
        for stable_directory in stable_directories:
            stable = _video_files(stable_directory)
            stable_by_stem = {path.stem.casefold(): path for path in stable}
            common = sorted(set(unstable_by_stem) & set(stable_by_stem))
            pairs = tuple(
                (unstable_by_stem[stem], stable_by_stem[stem]) for stem in common
            )
            if len(pairs) > len(best):
                best = pairs
    # The currently served archive contains an additional numbered pair 61,
    # while the paper defines 60 pairs. Preserve the published corpus exactly.
    by_stem = {unstable.stem.casefold(): (unstable, stable) for unstable, stable in best}
    published_stems = tuple(str(index) for index in range(1, 61))
    if all(stem in by_stem for stem in published_stems):
        best = tuple(by_stem[stem] for stem in published_stems)
    return DeepStabDataset(root.resolve(), best) if best else None


def find_deepstab() -> DeepStabDataset | None:
    root = DATASET_DIRECTORY / "DeepStab"
    download_root = Path.home() / "Downloads" / "DeepStab"
    candidates = (
        root,
        *tuple(path for path in root.glob("*") if path.is_dir()),
        download_root,
        *tuple(path for path in download_root.glob("*") if path.is_dir()),
    )
    for candidate in candidates:
        dataset = inspect_deepstab(candidate)
        if dataset is not None:
            return dataset
    return None


def _validate_deepstab(dataset: DeepStabDataset) -> None:
    if len(dataset.pairs) != DEEPSTAB_EXPECTED_PAIR_COUNT:
        raise SystemExit(
            "DeepStab is incomplete; found "
            f"{len(dataset.pairs)} of {DEEPSTAB_EXPECTED_PAIR_COUNT} paired videos."
        )


def require_deepstab() -> DeepStabDataset:
    dataset = find_deepstab()
    if dataset is None:
        raise SystemExit("DeepStab is not installed. Run 'make dataset-deepstab'.")
    _validate_deepstab(dataset)
    print(f"DeepStab: {len(dataset.pairs)} held-out pairs\nDataset: {dataset.root}")
    return dataset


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
            "MotionStab is not installed. Run 'make dataset' once, then "
            "run 'make benchmark-prepare' to stage a matched benchmark."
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
                    "Not enough free space to extract dataset: "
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


def _download_with_resume(url: str, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    offset = destination.stat().st_size if destination.is_file() else 0
    request = urllib.request.Request(url)
    if offset:
        request.add_header("Range", f"bytes={offset}-")
    with urllib.request.urlopen(request) as response:  # nosec: official fixed URL
        if offset and response.status != 206:
            offset = 0
            mode = "wb"
        else:
            mode = "ab" if offset else "wb"
        total = response.headers.get("Content-Length")
        expected = offset + int(total) if total else 0
        received = offset
        with destination.open(mode) as handle:
            while True:
                block = response.read(8 * 1024 * 1024)
                if not block:
                    break
                handle.write(block)
                received += len(block)
                if expected:
                    print(
                        f"\rDownloading DeepStab: {100.0 * received / expected:5.1f}%",
                        end="",
                        flush=True,
                    )
    print()


def download_deepstab() -> DeepStabDataset:
    existing = find_deepstab()
    if existing is not None:
        _validate_deepstab(existing)
        return existing
    destination = DATASET_DIRECTORY / "DeepStab"
    archive = destination / "DeepStab.zip"
    print("Downloading the official DeepStab dataset (about 7.9 GB)...", flush=True)
    _download_with_resume(DEEPSTAB_URL, archive)
    _extract_archive(archive, destination)
    dataset = find_deepstab()
    if dataset is None:
        raise SystemExit(
            "DeepStab extracted, but synchronized unstable/stable directories "
            "could not be identified. The archive was kept for inspection."
        )
    _validate_deepstab(dataset)
    archive.unlink()
    return dataset


def main() -> int:
    """Download or validate the official MotionStab dataset."""
    dataset = download_motionstab()
    print(f"Ready: {len(dataset.unstable_videos)} paired videos in {dataset.root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
