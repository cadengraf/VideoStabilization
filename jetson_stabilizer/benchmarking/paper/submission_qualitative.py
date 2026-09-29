"""Render explicitly selected MotionStab success and failure comparisons."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np

from jetson_stabilizer.benchmarking.paper.submission_quality import SUBMISSION_ROOT
from jetson_stabilizer.workflows import REPO_ROOT


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases-per-group", type=int, default=3)
    return parser.parse_args()


def submission_root() -> Path:
    decision_path = SUBMISSION_ROOT / "decision.json"
    if not decision_path.is_file():
        raise SystemExit("Run 'make final-quality' before rendering qualitative cases.")
    decision = json.loads(decision_path.read_text(encoding="utf-8"))
    if not decision.get("passed"):
        raise SystemExit("Submission quality decision did not pass.")
    root = REPO_ROOT / decision["artifacts"]
    if not (root / "decision.json").is_file():
        raise SystemExit(f"Submission artifact directory is incomplete: {root}")
    return root


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return [row for row in csv.DictReader(handle) if row.get("status") == "ok"]


def latex_escape(value: object) -> str:
    return str(value).replace("_", r"\_")


def diverse_selection(
    rows: list[dict[str, str]], count: int, reverse: bool
) -> list[dict[str, str]]:
    ranked = sorted(
        rows,
        key=lambda row: float(row["independent_hf_reduction_percent"]),
        reverse=reverse,
    )
    selected: list[dict[str, str]] = []
    used_categories: set[str] = set()
    for row in ranked:
        if row["category"] not in used_categories:
            selected.append(row)
            used_categories.add(row["category"])
        if len(selected) == count:
            return selected
    for row in ranked:
        if row not in selected:
            selected.append(row)
        if len(selected) == count:
            break
    return selected


def annotate(frame: np.ndarray, title: str, subtitle: str) -> np.ndarray:
    output = frame.copy()
    overlay = output.copy()
    cv2.rectangle(overlay, (0, 0), (output.shape[1], 64), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.68, output, 0.32, 0.0, output)
    cv2.putText(
        output, title, (14, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.62,
        (255, 255, 255), 2, cv2.LINE_AA,
    )
    cv2.putText(
        output, subtitle, (14, 51), cv2.FONT_HERSHEY_SIMPLEX, 0.44,
        (160, 230, 255), 1, cv2.LINE_AA,
    )
    return output


def render_case(row: dict[str, str], kind: str, root: Path) -> tuple[Path, np.ndarray]:
    sources = [Path(row[key]) for key in ("input", "output", "reference")]
    if not all(path.is_file() for path in sources):
        missing = [str(path) for path in sources if not path.is_file()]
        raise FileNotFoundError(f"Missing qualitative source(s): {missing}")
    captures = [cv2.VideoCapture(str(path)) for path in sources]
    if not all(capture.isOpened() for capture in captures):
        for capture in captures:
            capture.release()
        raise RuntimeError(f"Could not open every stream for {row['id']}")

    fps = captures[0].get(cv2.CAP_PROP_FPS) or 30.0
    total = int(captures[0].get(cv2.CAP_PROP_FRAME_COUNT))
    width = 480
    source_width = int(captures[0].get(cv2.CAP_PROP_FRAME_WIDTH))
    source_height = int(captures[0].get(cv2.CAP_PROP_FRAME_HEIGHT))
    height = max(2, round(source_height * width / max(source_width, 1)) // 2 * 2)
    case_name = row["id"].replace("/", "-")
    directory = root / kind / case_name
    directory.mkdir(parents=True, exist_ok=True)
    video = directory / "comparison.mp4"
    writer = cv2.VideoWriter(
        str(video), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width * 3 + 8, height)
    )
    if not writer.isOpened():
        for capture in captures:
            capture.release()
        raise RuntimeError(f"Could not create {video}")

    reduction = float(row["independent_hf_reduction_percent"])
    subtitle = f"{row['category']} | HF reduction {reduction:+.1f}%"
    sample_target = max(0, total // 2)
    sample: np.ndarray | None = None
    last_sample: np.ndarray | None = None
    frames = 0
    try:
        while True:
            decoded = [capture.read() for capture in captures]
            if not all(ok and frame is not None for ok, frame in decoded):
                break
            panels = [
                cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)
                for _, frame in decoded
            ]
            titles = ("UNSTABLE INPUT", "JETSONSTAB", "PAIRED REFERENCE")
            panels = [
                annotate(panel, title, subtitle) for panel, title in zip(panels, titles)
            ]
            divider = np.full((height, 4, 3), 235, dtype=np.uint8)
            comparison = np.hstack((panels[0], divider, panels[1], divider, panels[2]))
            writer.write(comparison)
            last_sample = comparison.copy()
            if frames == sample_target:
                sample = comparison.copy()
            frames += 1
            if frames % 300 == 0:
                print(f"{kind} {row['id']}: {frames} frames", flush=True)
    finally:
        writer.release()
        for capture in captures:
            capture.release()
    if sample is None:
        sample = last_sample
    if frames == 0 or sample is None:
        raise RuntimeError(f"No aligned frames rendered for {row['id']}")
    image = directory / "representative.jpg"
    if not cv2.imwrite(str(image), sample, [cv2.IMWRITE_JPEG_QUALITY, 92]):
        raise RuntimeError(f"Could not write {image}")
    return video, sample


def write_overview(samples: list[tuple[str, np.ndarray]], path: Path) -> None:
    if not samples:
        return
    target_width = 1200
    resized = []
    for label, image in samples:
        height = max(2, round(image.shape[0] * target_width / image.shape[1]))
        panel = cv2.resize(image, (target_width, height), interpolation=cv2.INTER_AREA)
        cv2.putText(
            panel, label.upper(), (14, panel.shape[0] - 14),
            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (40, 255, 255), 2, cv2.LINE_AA,
        )
        resized.append(panel)
    gap = np.full((10, target_width, 3), 28, dtype=np.uint8)
    overview = resized[0]
    for panel in resized[1:]:
        overview = np.vstack((overview, gap, panel))
    if not cv2.imwrite(str(path), overview, [cv2.IMWRITE_JPEG_QUALITY, 90]):
        raise RuntimeError(f"Could not write {path}")


def main() -> int:
    args = parse_args()
    if args.cases_per_group < 1:
        raise SystemExit("--cases-per-group must be positive")
    quality = submission_root()
    metrics = quality / "motionstab" / "risk" / "metrics" / "per_video.csv"
    rows = read_rows(metrics)
    successes = diverse_selection(
        [row for row in rows if float(row["independent_hf_reduction_percent"]) > 0],
        args.cases_per_group,
        True,
    )
    failures = diverse_selection(rows, args.cases_per_group, False)
    if len(successes) < args.cases_per_group or len(failures) < args.cases_per_group:
        raise SystemExit("Not enough successful and failed cases for qualitative output.")

    output = quality / "qualitative"
    output.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, object]] = []
    samples: list[tuple[str, np.ndarray]] = []
    for kind, selected in (("success", successes), ("failure", failures)):
        for row in selected:
            video, sample = render_case(row, kind, output)
            reduction = float(row["independent_hf_reduction_percent"])
            records.append(
                {
                    "type": kind,
                    "id": row["id"],
                    "category": row["category"],
                    "hf_reduction_percent": reduction,
                    "video": str(video.relative_to(REPO_ROOT)),
                }
            )
            samples.append((f"{kind}: {row['id']} ({reduction:+.1f}%)", sample))

    fields = list(records[0])
    with (output / "selection.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)
    markdown = [
        "# Qualitative successes and failures",
        "",
        "Successes are the largest positive HF reductions with category diversity; "
        "failures are the lowest reductions. Selection is metric-driven, not hand-picked.",
        "",
        "| Type | Video | Category | HF reduction | Comparison |",
        "|---|---|---|---:|---|",
    ]
    latex = [
        r"\begin{tabular}{llll}", r"\toprule",
        r"Type & Video & Category & HF reduction \\", r"\midrule",
    ]
    for record in records:
        relative = Path(str(record["video"])).relative_to(output.relative_to(REPO_ROOT))
        markdown.append(
            f"| {record['type']} | {record['id']} | {record['category']} | "
            f"{float(record['hf_reduction_percent']):+.1f}% | [{relative}]({relative}) |"
        )
        latex.append(
            f"{record['type']} & {latex_escape(record['id'])} & "
            f"{latex_escape(record['category'])} & "
            f"{float(record['hf_reduction_percent']):+.1f}\\% \\\\"
        )
    latex.extend([r"\bottomrule", r"\end{tabular}"])
    (output / "index.md").write_text("\n".join(markdown) + "\n", encoding="utf-8")
    (output / "table.tex").write_text("\n".join(latex) + "\n", encoding="utf-8")
    write_overview(samples, output / "overview.jpg")
    print(f"Qualitative index: {output / 'index.md'}", flush=True)
    print(f"Qualitative overview: {output / 'overview.jpg'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
