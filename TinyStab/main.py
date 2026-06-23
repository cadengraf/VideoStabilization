import argparse
import importlib.util
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
import yaml


MODEL_SIZE = (224, 126)  # width, height

DEFAULT_CONFIG = Path(__file__).with_name("config.yaml")

CAPTURE_DEFAULTS = {
    "source": "0",
    "weights": None,
    "output": None,
    "preview": True,
    "side_by_side": True,
    "print_affine": False,
    "smoothing": 0.90,
    "max_translation_fraction": 0.18,
    "max_rotation_degrees": 12.0,
    "device": "auto",
}


class DepthwiseBlock(nn.Module):
    def __init__(self, channels: int, stride: int = 1, expand: int = 2):
        super().__init__()
        hidden = channels * expand
        self.block = nn.Sequential(
            nn.Conv2d(channels, hidden, kernel_size=1, bias=False),
            nn.BatchNorm2d(hidden),
            nn.Hardswish(inplace=True),
            nn.Conv2d(
                hidden,
                hidden,
                kernel_size=3,
                stride=stride,
                padding=1,
                groups=hidden,
                bias=False,
            ),
            nn.BatchNorm2d(hidden),
            nn.Hardswish(inplace=True),
            nn.Conv2d(hidden, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
        )
        self.use_skip = stride == 1

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.block(x)
        return x + y if self.use_skip else y


class TinyStabAffineNet(nn.Module):
    """Predicts a curr->prev affine warp from two 224x126 grayscale frames."""

    def __init__(self, width: int = MODEL_SIZE[0], height: int = MODEL_SIZE[1]):
        super().__init__()
        self.width = width
        self.height = height
        self.stem = nn.Sequential(
            nn.Conv2d(2, 16, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(16),
            nn.Hardswish(inplace=True),
            DepthwiseBlock(16),
            DepthwiseBlock(16, stride=2),
            DepthwiseBlock(16),
            nn.Conv2d(16, 32, kernel_size=1, bias=False),
            nn.BatchNorm2d(32),
            nn.Hardswish(inplace=True),
            DepthwiseBlock(32, stride=2),
            DepthwiseBlock(32),
            nn.Conv2d(32, 48, kernel_size=1, bias=False),
            nn.BatchNorm2d(48),
            nn.Hardswish(inplace=True),
            DepthwiseBlock(48, stride=2),
            DepthwiseBlock(48),
        )
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(48, 32),
            nn.Hardswish(inplace=True),
            nn.Linear(32, 6),
        )
        self.register_buffer(
            "identity",
            torch.tensor([1.0, 0.0, 0.0, 0.0, 1.0, 0.0], dtype=torch.float32),
        )
        self.register_buffer(
            "affine_scale",
            torch.tensor([0.10, 0.05, 0.20, 0.05, 0.10, 0.20], dtype=torch.float32),
        )
        self._init_head()

    def _init_head(self) -> None:
        last = self.head[-1]
        nn.init.zeros_(last.weight)
        nn.init.zeros_(last.bias)

    def forward(self, prev_gray: torch.Tensor, curr_gray: torch.Tensor) -> torch.Tensor:
        x = torch.cat((prev_gray, curr_gray), dim=1)
        delta = self.head(self.stem(x))
        return self.identity.to(delta.dtype).unsqueeze(0) + delta * self.affine_scale.to(
            delta.dtype
        )


def affine_to_matrix(theta: torch.Tensor) -> torch.Tensor:
    return theta.view(-1, 2, 3)


def warp_tensor(image: torch.Tensor, theta: torch.Tensor) -> torch.Tensor:
    grid = F.affine_grid(affine_to_matrix(theta), image.shape, align_corners=False)
    return F.grid_sample(
        image,
        grid,
        mode="bilinear",
        padding_mode="border",
        align_corners=False,
    )


def ssim_loss(x: torch.Tensor, y: torch.Tensor, window: int = 7) -> torch.Tensor:
    pad = window // 2
    c1 = 0.01**2
    c2 = 0.03**2
    mu_x = F.avg_pool2d(x, window, stride=1, padding=pad)
    mu_y = F.avg_pool2d(y, window, stride=1, padding=pad)
    sigma_x = F.avg_pool2d(x * x, window, stride=1, padding=pad) - mu_x * mu_x
    sigma_y = F.avg_pool2d(y * y, window, stride=1, padding=pad) - mu_y * mu_y
    sigma_xy = F.avg_pool2d(x * y, window, stride=1, padding=pad) - mu_x * mu_y
    ssim = ((2 * mu_x * mu_y + c1) * (2 * sigma_xy + c2)) / (
        (mu_x * mu_x + mu_y * mu_y + c1) * (sigma_x + sigma_y + c2)
    )
    return torch.clamp((1.0 - ssim) * 0.5, 0.0, 1.0).mean()


@dataclass
class TinyStabLossWeights:
    photometric: float = 1.0
    ssim: float = 0.25
    regularization: float = 0.02
    temporal: float = 0.10


def tinystab_loss(
    prev_gray: torch.Tensor,
    curr_gray: torch.Tensor,
    theta: torch.Tensor,
    prev_theta: Optional[torch.Tensor] = None,
    weights: TinyStabLossWeights = TinyStabLossWeights(),
) -> Tuple[torch.Tensor, dict]:
    warped = warp_tensor(curr_gray, theta)
    identity = torch.tensor(
        [1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
        device=theta.device,
        dtype=theta.dtype,
    ).unsqueeze(0)
    photo = F.l1_loss(warped, prev_gray)
    ssim = ssim_loss(warped, prev_gray)
    regularization = F.mse_loss(theta, identity.expand_as(theta))
    if prev_theta is None:
        temporal = torch.zeros((), device=theta.device, dtype=theta.dtype)
    else:
        temporal = F.mse_loss(theta, prev_theta.detach())
    total = (
        weights.photometric * photo
        + weights.ssim * ssim
        + weights.regularization * regularization
        + weights.temporal * temporal
    )
    return total, {
        "photometric": float(photo.detach().cpu()),
        "ssim": float(ssim.detach().cpu()),
        "regularization": float(regularization.detach().cpu()),
        "temporal": float(temporal.detach().cpu()),
    }


@dataclass
class TinyStabConfig:
    model_size: Tuple[int, int] = MODEL_SIZE
    smoothing: float = 0.90
    max_translation_fraction: float = 0.18
    max_rotation_degrees: float = 12.0
    device: str = "cuda" if torch.cuda.is_available() else "cpu"


class TinyStab:
    def __init__(
        self,
        weights_path: Optional[str] = None,
        config: Optional[TinyStabConfig] = None,
    ):
        self.config = config or TinyStabConfig()
        self.device = torch.device(self.config.device)
        self.model = TinyStabAffineNet(*self.config.model_size).to(self.device).eval()
        if weights_path:
            self.load(weights_path)
        self._smoothed_theta = np.array(
            [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32
        )

    def load(self, path: str) -> None:
        checkpoint = torch.load(path, map_location=self.device)
        state = checkpoint.get("model", checkpoint)
        self.model.load_state_dict(state)
        self.model.eval()

    def save(self, path: str) -> None:
        torch.save({"model": self.model.state_dict()}, path)

    def reset(self) -> None:
        self._smoothed_theta[:] = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0))

    def predict_affine(self, prev_gray: np.ndarray, curr_gray: np.ndarray) -> np.ndarray:
        prev = self._prepare_frame(prev_gray)
        curr = self._prepare_frame(curr_gray)
        with torch.no_grad():
            theta = self.model(prev, curr).squeeze(0).detach().cpu().numpy()
        return self._normalized_to_cv2(theta, curr_gray.shape[:2])

    def smooth_affine(self, affine: np.ndarray) -> np.ndarray:
        alpha = float(np.clip(self.config.smoothing, 0.0, 0.999))
        self._smoothed_theta = alpha * self._smoothed_theta + (1.0 - alpha) * affine
        return self._smoothed_theta.copy()

    def stabilize(
        self,
        prev_frame_gray: np.ndarray,
        curr_frame_gray: np.ndarray,
        frame_to_warp: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        stabilized, _ = self.stabilize_with_transform(
            prev_frame_gray,
            curr_frame_gray,
            frame_to_warp,
        )
        return stabilized

    def stabilize_with_transform(
        self,
        prev_frame_gray: np.ndarray,
        curr_frame_gray: np.ndarray,
        frame_to_warp: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        if frame_to_warp is None:
            frame_to_warp = curr_frame_gray
        affine = self.smooth_affine(self.predict_affine(prev_frame_gray, curr_frame_gray))
        height, width = frame_to_warp.shape[:2]
        stabilized = cv2.warpAffine(
            frame_to_warp,
            affine,
            (width, height),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )
        return stabilized, affine

    def export_onnx(self, output_path: str, opset: int = 17) -> None:
        if importlib.util.find_spec("onnx") is None:
            raise RuntimeError("ONNX export requires the Python package 'onnx'.")
        width, height = self.config.model_size
        dummy_prev = torch.zeros(1, 1, height, width, device=self.device)
        dummy_curr = torch.zeros(1, 1, height, width, device=self.device)
        torch.onnx.export(
            self.model,
            (dummy_prev, dummy_curr),
            output_path,
            input_names=["prev_gray", "curr_gray"],
            output_names=["affine_theta"],
            dynamic_axes={"prev_gray": {0: "batch"}, "curr_gray": {0: "batch"}},
            opset_version=opset,
        )

    def tensorrt_fp16_command(self, onnx_path: str, engine_path: str) -> str:
        return (
            "trtexec "
            f"--onnx={onnx_path} "
            f"--saveEngine={engine_path} "
            "--fp16 "
            "--minShapes=prev_gray:1x1x126x224,curr_gray:1x1x126x224 "
            "--optShapes=prev_gray:1x1x126x224,curr_gray:1x1x126x224 "
            "--maxShapes=prev_gray:1x1x126x224,curr_gray:1x1x126x224"
        )

    def _prepare_frame(self, frame: np.ndarray) -> torch.Tensor:
        if frame.ndim == 3:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        width, height = self.config.model_size
        resized = cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)
        tensor = torch.from_numpy(resized.astype(np.float32))
        if tensor.max() > 1.5:
            tensor = tensor / 255.0
        return tensor.unsqueeze(0).unsqueeze(0).to(self.device)

    def _normalized_to_cv2(self, theta: np.ndarray, frame_shape: Tuple[int, int]) -> np.ndarray:
        height, width = frame_shape
        matrix = theta.reshape(2, 3).astype(np.float32)
        matrix[0, 2] *= width * self.config.max_translation_fraction
        matrix[1, 2] *= height * self.config.max_translation_fraction
        rotation_limit = np.deg2rad(self.config.max_rotation_degrees)
        matrix[0, 1] = np.clip(matrix[0, 1], -rotation_limit, rotation_limit)
        matrix[1, 0] = np.clip(matrix[1, 0], -rotation_limit, rotation_limit)
        return matrix


def train_step(
    model: TinyStabAffineNet,
    optimizer: torch.optim.Optimizer,
    prev_gray: torch.Tensor,
    curr_gray: torch.Tensor,
    prev_theta: Optional[torch.Tensor] = None,
    weights: TinyStabLossWeights = TinyStabLossWeights(),
) -> Tuple[torch.Tensor, dict]:
    model.train()
    optimizer.zero_grad(set_to_none=True)
    theta = model(prev_gray, curr_gray)
    loss, parts = tinystab_loss(prev_gray, curr_gray, theta, prev_theta, weights)
    loss.backward()
    optimizer.step()
    parts["total"] = float(loss.detach().cpu())
    return theta.detach(), parts


def export_cli(args: argparse.Namespace) -> None:
    stabilizer = TinyStab(args.weights)
    try:
        stabilizer.export_onnx(args.onnx)
    except RuntimeError as exc:
        raise SystemExit(f"export failed: {exc}") from exc
    print(f"wrote ONNX: {args.onnx}")
    print(stabilizer.tensorrt_fp16_command(args.onnx, args.engine))


def _camera_source(value: str):
    try:
        return int(value)
    except ValueError:
        return value


def _open_capture(source) -> cv2.VideoCapture:
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise SystemExit(f"could not open video source: {source!r}")
    return cap


def _make_writer(path: Optional[str], fps: float, width: int, height: int):
    if not path:
        return None
    writer = cv2.VideoWriter(
        path,
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps if fps > 0 else 30.0,
        (width, height),
    )
    if not writer.isOpened():
        raise SystemExit(f"could not write output video: {path!r}")
    return writer


def _label_frame(frame: np.ndarray, label: str) -> np.ndarray:
    labeled = frame.copy()
    cv2.putText(
        labeled,
        label,
        (16, 34),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 255),
        2,
        cv2.LINE_AA,
    )
    return labeled


def run_capture_cli(args: argparse.Namespace) -> None:
    source = _camera_source(args.source)
    cap = _open_capture(source)
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    config = TinyStabConfig(
        smoothing=args.smoothing,
        max_translation_fraction=args.max_translation_fraction,
        max_rotation_degrees=args.max_rotation_degrees,
        device=device,
    )
    stabilizer = TinyStab(args.weights, config)

    ok, prev_frame = cap.read()
    if not ok:
        cap.release()
        raise SystemExit("video source opened but did not return a frame")

    height, width = prev_frame.shape[:2]
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    writer = _make_writer(args.output, fps, width, height)
    prev_gray = cv2.cvtColor(prev_frame, cv2.COLOR_BGR2GRAY)

    if writer is not None:
        writer.write(prev_frame)

    print(f"reading from {source!r}")
    if args.output:
        print(f"writing stabilized video to {args.output!r}")
    if args.preview:
        print("press q or Esc to quit")

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            curr_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            stabilized, affine = stabilizer.stabilize_with_transform(
                prev_gray,
                curr_gray,
                frame,
            )

            if writer is not None:
                writer.write(stabilized)

            if args.preview:
                shown = stabilized
                if args.side_by_side:
                    shown = cv2.hconcat(
                        [
                            _label_frame(frame, "original"),
                            _label_frame(stabilized, "stabilized"),
                        ]
                    )
                cv2.imshow("TinyStab", shown)
                if cv2.waitKey(1) & 0xFF in (27, ord("q")):
                    break

            if args.print_affine:
                print(np.array2string(affine, precision=4, suppress_small=True))

            prev_gray = curr_gray
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        if args.preview:
            cv2.destroyAllWindows()


def demo_cli(args: argparse.Namespace) -> None:
    stabilizer = TinyStab(getattr(args, "weights", None))
    prev = np.random.randint(0, 256, (480, 640), dtype=np.uint8)
    curr = np.roll(prev, shift=(3, -5), axis=(0, 1))
    stabilized, affine = stabilizer.stabilize_with_transform(prev, curr)
    print("stabilized frame shape:", stabilized.shape)
    print("smoothed affine:")
    print(np.array2string(affine, precision=4, suppress_small=True))


def add_capture_args(parser: argparse.ArgumentParser, positional_source: bool) -> None:
    if positional_source:
        parser.add_argument(
            "source",
            nargs="?",
            default=None,
            help="video path, camera index, device path, or stream URL",
        )
    else:
        parser.add_argument(
            "--source",
            default=None,
            help="video path, camera index, device path, or stream URL; default: 0",
        )
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--weights", default=None)
    parser.add_argument("--output", "-o", default=None)
    parser.add_argument(
        "--preview",
        action=argparse.BooleanOptionalAction,
        default=None,
    )
    parser.add_argument(
        "--side-by-side",
        action=argparse.BooleanOptionalAction,
        default=None,
    )
    parser.add_argument(
        "--print-affine",
        action=argparse.BooleanOptionalAction,
        default=None,
    )


def load_capture_config(path: str) -> dict:
    config = CAPTURE_DEFAULTS.copy()
    config_path = Path(path)
    if config_path.is_file():
        with config_path.open("r", encoding="utf-8") as config_file:
            user_config = yaml.safe_load(config_file) or {}
        for key in config:
            if key in user_config:
                config[key] = user_config[key]
    return config


def apply_capture_config(args: argparse.Namespace) -> argparse.Namespace:
    config = load_capture_config(args.config)
    for key, value in config.items():
        if getattr(args, key, None) is None:
            setattr(args, key, value)
    return args


def parse_args() -> argparse.Namespace:
    known_commands = {"demo", "video", "stream", "export"}
    if len(sys.argv) == 1 or sys.argv[1] not in known_commands:
        parser = argparse.ArgumentParser(description="TinyStab-Affine")
        add_capture_args(parser, positional_source=True)
        args = parser.parse_args()
        args.command = "capture"
        return apply_capture_config(args)

    parser = argparse.ArgumentParser(description="TinyStab-Affine")
    subparsers = parser.add_subparsers(dest="command")

    demo = subparsers.add_parser("demo", help="run a synthetic smoke test")
    demo.add_argument("--weights", default=None)

    video = subparsers.add_parser("video", help="stabilize any OpenCV video source")
    add_capture_args(video, positional_source=True)

    stream = subparsers.add_parser("stream", help="alias for live/video sources")
    add_capture_args(stream, positional_source=False)

    export = subparsers.add_parser("export", help="export PyTorch model to ONNX")
    export.add_argument("--weights", default=None)
    export.add_argument("--onnx", default="tinystab_affine.onnx")
    export.add_argument("--engine", default="tinystab_affine_fp16.engine")
    args = parser.parse_args()
    if args.command in ("video", "stream"):
        args = apply_capture_config(args)
    return args


if __name__ == "__main__":
    cli_args = parse_args()
    if cli_args.command == "export":
        export_cli(cli_args)
    elif cli_args.command in ("capture", "video", "stream"):
        run_capture_cli(cli_args)
    else:
        demo_cli(cli_args)
