"""Run the pinned official NNDVS model on the MotionStab release.

The upstream evaluator is CUDA-only and assumes a reorganized copy of NUS.
This adapter changes only device and file handling: it imports the upstream
network and warper, loads the upstream checkpoint, and feeds the released
MotionStab ``*-fi.npy`` fields in the same 30-motion causal windows.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np


NNDVS_REPOSITORY = "https://github.com/liuzhen03/NNDVS"
NNDVS_COMMIT = "3e6ed7c8d1c1edb6e1c0e8ba9d376b6951def994"
NNDVS_CHECKPOINT_SHA256 = (
    "b67ab72e32a22d736039c5339b49f7e2bdb8357dba6f6f0b71df522aa417652e"
)
PAPER = "Minimum Latency Deep Online Video Stabilization (ICCV 2023)"
EXPECTED_CATEGORIES = ("Crowd", "Parallax", "QuickRotation", "Regular", "Zooming")
EXPECTED_VIDEOS = 220
RADIUS = 15


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def natural_key(path: Path) -> tuple[object, ...]:
    stem = path.name.split("-", 1)[0]
    return (int(stem),) if stem.isdigit() else (stem,)


def causal_windows(flows: np.ndarray, radius: int = RADIUS) -> np.ndarray:
    """Return upstream-equivalent (N, 4r, H, W) causal model inputs."""
    count = flows.shape[0] - 2 * radius + 1
    if flows.ndim != 4 or flows.shape[-1] != 2 or count <= 0:
        raise ValueError(f"Unexpected NNDVS motion shape: {flows.shape}")
    windows = np.lib.stride_tricks.sliding_window_view(
        flows, 2 * radius, axis=0
    )
    # sliding_window_view yields N,H,W,2,T. Upstream concatenates [x,y]
    # channels for each time step.
    return np.ascontiguousarray(
        windows[:count].transpose(0, 4, 3, 1, 2).reshape(
            count, 4 * radius, flows.shape[1], flows.shape[2]
        )
    )


def causal_window_batch(
    flows: np.ndarray, start: int, stop: int, radius: int = RADIUS
) -> np.ndarray:
    """Materialize only one inference batch instead of every video window."""
    return np.stack(
        [
            flows[index : index + 2 * radius]
            .transpose(0, 3, 1, 2)
            .reshape(4 * radius, flows.shape[1], flows.shape[2])
            for index in range(start, stop)
        ]
    )


def video_metadata(path: Path) -> dict[str, object]:
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        capture.release()
        raise RuntimeError(f"Could not open video: {path}")
    metadata = {
        "frames": int(round(capture.get(cv2.CAP_PROP_FRAME_COUNT))),
        "width": int(round(capture.get(cv2.CAP_PROP_FRAME_WIDTH))),
        "height": int(round(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))),
        "fps": float(capture.get(cv2.CAP_PROP_FPS)),
        "fourcc": int(round(capture.get(cv2.CAP_PROP_FOURCC))),
    }
    capture.release()
    return metadata


def output_matches_source(source: Path, output: Path) -> bool:
    try:
        source_meta = video_metadata(source)
        output_meta = video_metadata(output)
    except RuntimeError:
        return False
    if any(
        output_meta[key] != source_meta[key]
        for key in ("frames", "width", "height")
    ):
        return False
    return abs(float(output_meta["fps"]) - float(source_meta["fps"])) <= max(
        0.05, 0.005 * float(source_meta["fps"])
    )


def git_revision(repository: Path) -> str:
    return subprocess.run(
        ["git", "-C", str(repository), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def summarize_status(rows: dict[str, dict[str, object]]) -> dict[str, object]:
    groups: dict[str, list[dict[str, object]]] = {"ALL": list(rows.values())}
    for identifier, row in rows.items():
        groups.setdefault(identifier.split("/", 1)[0], []).append(row)
    summary: dict[str, object] = {"videos": len(rows), "groups": {}}
    for group, records in groups.items():
        metrics: dict[str, object] = {"videos": len(records)}
        for key in (
            "valid_output_ratio_mean",
            "valid_output_ratio_p05",
            "valid_output_ratio_min",
            "inference_fps",
            "wall_fps",
        ):
            values = [float(row[key]) for row in records if key in row]
            if values:
                metrics[key] = {
                    "n": len(values),
                    "mean": float(np.mean(values)),
                    "median": float(np.median(values)),
                    "min": float(np.min(values)),
                }
        summary["groups"][group] = metrics
    return summary


def load_upstream(repository: Path, device_name: str):
    try:
        import torch
        import torch.nn.functional as functional
    except ImportError as error:
        raise SystemExit(
            "NNDVS needs PyTorch in its separate baseline environment. "
            "Use a build compatible with that machine; keep JetPack's PyTorch on Jetson."
        ) from error

    sys.path.insert(0, str(repository))
    from image_warper import FlowWarper  # type: ignore
    from model import PathSmoothUNet  # type: ignore

    if device_name == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "cpu"
    if device_name == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA was requested for NNDVS but torch.cuda is unavailable")
    device = torch.device(device_name)
    checkpoint_path = repository / "pretrained" / "pretrained_model.pth.tar"
    if sha256(checkpoint_path) != NNDVS_CHECKPOINT_SHA256:
        raise SystemExit(f"Unexpected NNDVS checkpoint hash: {checkpoint_path}")
    try:
        checkpoint = torch.load(
            checkpoint_path, map_location=device, weights_only=False
        )
    except TypeError:  # torch 1.9 has no weights_only argument.
        checkpoint = torch.load(checkpoint_path, map_location=device)
    model = torch.nn.DataParallel(PathSmoothUNet(4 * RADIUS))
    model.load_state_dict(checkpoint["state_dict"])
    model.to(device).eval()
    return torch, functional, FlowWarper, model, device


def valid_output_ratio(warp: np.ndarray) -> float:
    """Exact fraction of output samples whose remap coordinates stay in-frame."""
    height, width = warp.shape[:2]
    grid_x, grid_y = np.meshgrid(
        np.arange(width, dtype=np.float32), np.arange(height, dtype=np.float32)
    )
    source_x = grid_x - warp[..., 0]
    source_y = grid_y - warp[..., 1]
    valid = (
        (source_x >= 0.0)
        & (source_x <= width - 1)
        & (source_y >= 0.0)
        & (source_y <= height - 1)
    )
    return float(np.mean(valid))


def measure_motion_validity(
    flows: np.ndarray,
    frame_limit: int,
    frame_size: tuple[int, int],
    runtime,
    batch_size: int,
) -> dict[str, float]:
    torch, functional, _, model, device = runtime
    warmup = min(2 * RADIUS, frame_limit)
    ratios = [1.0] * warmup
    usable = min(flows.shape[0] - 2 * RADIUS + 1, frame_limit - warmup)
    for start in range(0, usable, batch_size):
        stop = min(usable, start + batch_size)
        batch = -causal_window_batch(flows, start, stop)
        tensor = torch.from_numpy(batch).float().to(device)
        with torch.inference_mode():
            prediction = model(tensor)
            prediction = functional.interpolate(
                prediction,
                size=(frame_size[1], frame_size[0]),
                mode="bilinear",
                align_corners=True,
            )
        warps = prediction.detach().cpu().numpy().transpose(0, 2, 3, 1)
        ratios.extend(valid_output_ratio(warp) for warp in warps)
    values = np.asarray(ratios, dtype=np.float64)
    return {
        "valid_output_ratio_mean": float(np.mean(values)),
        "valid_output_ratio_p05": float(np.percentile(values, 5)),
        "valid_output_ratio_min": float(np.min(values)),
    }


def render_video(
    source: Path,
    motion_path: Path,
    output: Path,
    runtime,
    batch_size: int,
    measure_validity: bool,
) -> dict[str, object]:
    torch, functional, FlowWarper, model, device = runtime
    source_meta = video_metadata(source)
    existing = None
    if output.is_file():
        try:
            existing = video_metadata(output)
        except RuntimeError:
            pass
    if existing and all(
        existing[key] == source_meta[key] for key in ("frames", "width", "height")
    ):
        result = {
            "status": "resumed",
            **source_meta,
            "source_sha256": sha256(source),
            "motion_sha256": sha256(motion_path),
            "output_sha256": sha256(output),
        }
        if measure_validity:
            flows = np.load(motion_path)
            result.update(
                measure_motion_validity(
                    flows,
                    min(int(source_meta["frames"]), flows.shape[0] + 1),
                    (int(source_meta["width"]), int(source_meta["height"])),
                    runtime,
                    batch_size,
                )
            )
        return result

    flows = np.load(motion_path)
    window_count = flows.shape[0] - 2 * RADIUS + 1
    if flows.ndim != 4 or flows.shape[-1] != 2 or window_count <= 0:
        raise ValueError(f"Unexpected NNDVS motion shape: {flows.shape}")
    frame_limit = min(int(source_meta["frames"]), flows.shape[0] + 1)
    warmup = min(2 * RADIUS, frame_limit)
    capture = cv2.VideoCapture(str(source))
    output.parent.mkdir(parents=True, exist_ok=True)
    partial = output.with_name(output.stem + ".partial.mp4")
    writer = cv2.VideoWriter(
        str(partial),
        cv2.VideoWriter_fourcc(*"mp4v"),
        float(source_meta["fps"]),
        (int(source_meta["width"]), int(source_meta["height"])),
    )
    if not writer.isOpened():
        capture.release()
        raise RuntimeError(f"Could not create video: {partial}")
    warper = FlowWarper()
    warper.initialize(int(source_meta["width"]), int(source_meta["height"]))
    inference_seconds = 0.0
    valid_ratios = [1.0] * warmup
    written = 0
    started = time.perf_counter()
    try:
        zero_warp = np.zeros(
            (int(source_meta["height"]), int(source_meta["width"]), 2),
            dtype=np.float32,
        )
        for _ in range(warmup):
            ok, frame = capture.read()
            if not ok:
                break
            writer.write(warper.warp_image(frame, zero_warp))
            written += 1

        usable = min(window_count, frame_limit - written)
        for start in range(0, usable, batch_size):
            stop = min(usable, start + batch_size)
            batch = -causal_window_batch(flows, start, stop)
            tensor = torch.from_numpy(batch).float().to(device)
            tick = time.perf_counter()
            with torch.inference_mode():
                prediction = model(tensor)
                prediction = functional.interpolate(
                    prediction,
                    size=(int(source_meta["height"]), int(source_meta["width"])),
                    mode="bilinear",
                    align_corners=True,
                )
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            inference_seconds += time.perf_counter() - tick
            warps = prediction.detach().cpu().numpy().transpose(0, 2, 3, 1)
            for warp in warps:
                ok, frame = capture.read()
                if not ok:
                    break
                writer.write(warper.warp_image(frame, warp))
                valid_ratios.append(valid_output_ratio(warp))
                written += 1
    finally:
        capture.release()
        writer.release()
    elapsed = time.perf_counter() - started
    rendered = video_metadata(partial)
    if written != frame_limit or int(rendered["frames"]) != frame_limit:
        raise RuntimeError(
            f"NNDVS wrote {rendered['frames']} of {frame_limit} frames for {source}"
        )
    partial.replace(output)
    validity = np.asarray(valid_ratios, dtype=np.float64)
    return {
        "status": "ok",
        **rendered,
        "inference_seconds": inference_seconds,
        "wall_seconds": elapsed,
        "inference_fps": (written - warmup) / max(inference_seconds, 1e-9),
        "wall_fps": written / max(elapsed, 1e-9),
        "valid_output_ratio_mean": float(np.mean(validity)),
        "valid_output_ratio_p05": float(np.percentile(validity, 5)),
        "valid_output_ratio_min": float(np.min(validity)),
        "source_sha256": sha256(source),
        "motion_sha256": sha256(motion_path),
        "output_sha256": sha256(output),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repository", required=True, type=Path)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--categories", nargs="*", default=list(EXPECTED_CATEGORIES))
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument(
        "--measure-validity",
        action="store_true",
        help="replay existing outputs to measure exact source-backed pixels",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    repository = args.repository.resolve()
    dataset = args.dataset.resolve()
    output = args.output.resolve()
    if git_revision(repository) != NNDVS_COMMIT:
        raise SystemExit(f"NNDVS checkout is not pinned to {NNDVS_COMMIT}")
    unknown = sorted(set(args.categories) - set(EXPECTED_CATEGORIES))
    if unknown:
        raise SystemExit(f"Unknown MotionStab categories: {', '.join(unknown)}")
    if args.batch_size < 1:
        raise SystemExit("--batch-size must be positive")

    runtime = load_upstream(repository, args.device)
    torch, _, _, _, device = runtime
    output.mkdir(parents=True, exist_ok=True)
    rows: dict[str, dict[str, object]] = {}
    status_path = output / "run_status.json"
    if status_path.is_file():
        rows = json.loads(status_path.read_text(encoding="utf-8")).get("videos", {})
    for category in args.categories:
        sources = sorted((dataset / category).glob("*-unstab.mp4"), key=natural_key)
        if not sources:
            raise SystemExit(f"No MotionStab videos found in {dataset / category}")
        for index, source in enumerate(sources, 1):
            identifier = source.name.removesuffix("-unstab.mp4")
            motion = source.with_name(identifier + "-fi.npy")
            if not motion.is_file():
                raise SystemExit(f"Missing released motion field: {motion}")
            destination = output / category / f"{identifier}.mp4"
            print(f"NNDVS {category} {index}/{len(sources)}: {source.name}", flush=True)
            key = f"{category}/{identifier}"
            result = render_video(
                source,
                motion,
                destination,
                runtime,
                args.batch_size,
                args.measure_validity,
            )
            rows[key] = {**rows.get(key, {}), **result}
            status_path.write_text(
                json.dumps({"videos": rows}, indent=2) + "\n", encoding="utf-8"
            )

    provenance = {
        "paper": PAPER,
        "source": NNDVS_REPOSITORY,
        "version": NNDVS_COMMIT,
        "checkpoint_sha256": NNDVS_CHECKPOINT_SHA256,
        "runner": "official network/checkpoint/warper with device-neutral I/O adapter",
        "parameters": {"net_radius": RADIUS, "latency": 0, "batch_size": args.batch_size},
        "causal": True,
        "lookahead_frames": 0,
        "warmup_policy": "first 30 frames use the upstream zero warp",
        "border_policy": "upstream cv2.remap constant border; no added crop",
        "output_codec": "mp4v",
        "device": str(device),
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "opencv": cv2.__version__,
            "platform": platform.platform(),
        },
    }
    (output / "provenance.json").write_text(
        json.dumps(provenance, indent=2) + "\n", encoding="utf-8"
    )
    (output / "summary.json").write_text(
        json.dumps(summarize_status(rows), indent=2) + "\n", encoding="utf-8"
    )
    complete = (
        all(
            (
                output
                / category
                / f"{source.name.removesuffix('-unstab.mp4')}.mp4"
            ).is_file()
            and output_matches_source(
                source,
                output
                / category
                / f"{source.name.removesuffix('-unstab.mp4')}.mp4",
            )
            for category in EXPECTED_CATEGORIES
            for source in (dataset / category).glob("*-unstab.mp4")
        )
        and sum(
            1
            for category in EXPECTED_CATEGORIES
            for _ in (dataset / category).glob("*-unstab.mp4")
        )
        == EXPECTED_VIDEOS
    )
    ready = output / "READY"
    if complete:
        ready.write_text(
            f"version={NNDVS_COMMIT}\nvideos={EXPECTED_VIDEOS}\n", encoding="utf-8"
        )
        print(f"Complete official NNDVS baseline: {output}")
    else:
        ready.unlink(missing_ok=True)
        print(f"Partial NNDVS run saved safely (not included by make benchmark): {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
