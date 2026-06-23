import argparse
import random
import time
from pathlib import Path
from typing import Dict, List

import cv2
import numpy as np
import torch
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader, Dataset

try:
    from main import MODEL_SIZE, TinyStabAffineNet, ssim_loss, warp_tensor
except ImportError:
    from TinyStab.main import MODEL_SIZE, TinyStabAffineNet, ssim_loss, warp_tensor


DEFAULT_CONFIG = Path(__file__).with_name("train_config.yaml")


def load_config(path: str) -> Dict:
    with open(path, "r", encoding="utf-8") as config_file:
        return yaml.safe_load(config_file) or {}


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(name)


def scan_videos(roots: List[str], extensions: List[str]) -> List[Path]:
    video_paths = []
    allowed = {ext.lower() for ext in extensions}
    for root in roots:
        root_path = Path(root)
        if not root_path.is_absolute():
            root_path = Path(__file__).resolve().parent / root_path
        if not root_path.exists():
            continue
        video_paths.extend(
            path for path in root_path.rglob("*") if path.suffix.lower() in allowed
        )
    return sorted(video_paths)


class RandomVideoFrameDataset(Dataset):
    def __init__(
        self,
        video_paths: List[Path],
        samples_per_epoch: int,
        size=MODEL_SIZE,
        min_frame: int = 0,
    ):
        if not video_paths:
            raise ValueError("No training videos found. Add videos to TinyStab/train_videos.")
        self.video_paths = video_paths
        self.samples_per_epoch = samples_per_epoch
        self.size = size
        self.min_frame = max(0, min_frame)
        self.frame_counts = [self._frame_count(path) for path in video_paths]

    def __len__(self) -> int:
        return self.samples_per_epoch

    def __getitem__(self, _index: int) -> torch.Tensor:
        for _attempt in range(8):
            video_index = random.randrange(len(self.video_paths))
            frame = self._read_random_frame(
                self.video_paths[video_index],
                self.frame_counts[video_index],
            )
            if frame is not None:
                return frame
        raise RuntimeError("Could not read a frame from the configured videos")

    def _frame_count(self, path: Path) -> int:
        cap = cv2.VideoCapture(str(path))
        count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        return max(count, self.min_frame + 1)

    def _read_random_frame(self, path: Path, frame_count: int):
        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            return None
        frame_index = random.randint(self.min_frame, max(self.min_frame, frame_count - 1))
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
        ok, frame = cap.read()
        cap.release()
        if not ok or frame is None:
            return None

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        width, height = self.size
        gray = cv2.resize(gray, (width, height), interpolation=cv2.INTER_AREA)
        gray = gray.astype(np.float32) / 255.0
        return torch.from_numpy(gray).unsqueeze(0)


def invert_affine(theta: torch.Tensor) -> torch.Tensor:
    batch = theta.shape[0]
    matrix = theta.view(batch, 2, 3)
    bottom = torch.tensor([0.0, 0.0, 1.0], device=theta.device, dtype=theta.dtype)
    bottom = bottom.view(1, 1, 3).expand(batch, -1, -1)
    homogeneous = torch.cat((matrix, bottom), dim=1)
    inverse = torch.linalg.inv(homogeneous)[:, :2, :]
    return inverse.reshape(batch, 6)


def random_affine(batch_size: int, device: torch.device, cfg: Dict) -> torch.Tensor:
    max_translation = float(cfg["max_translation_fraction"])
    max_rotation = np.deg2rad(float(cfg["max_rotation_degrees"]))
    max_scale_delta = float(cfg["max_scale_delta"])
    max_shear = float(cfg["max_shear"])

    tx = torch.empty(batch_size, device=device).uniform_(-max_translation, max_translation)
    ty = torch.empty(batch_size, device=device).uniform_(-max_translation, max_translation)
    angle = torch.empty(batch_size, device=device).uniform_(-max_rotation, max_rotation)
    scale = 1.0 + torch.empty(batch_size, device=device).uniform_(
        -max_scale_delta,
        max_scale_delta,
    )
    shear_x = torch.empty(batch_size, device=device).uniform_(-max_shear, max_shear)
    shear_y = torch.empty(batch_size, device=device).uniform_(-max_shear, max_shear)

    cos_a = torch.cos(angle) * scale
    sin_a = torch.sin(angle) * scale

    theta = torch.zeros(batch_size, 6, device=device)
    theta[:, 0] = cos_a
    theta[:, 1] = -sin_a + shear_x
    theta[:, 2] = tx
    theta[:, 3] = sin_a + shear_y
    theta[:, 4] = cos_a
    theta[:, 5] = ty
    return theta


def augment_current(curr: torch.Tensor, cfg: Dict) -> torch.Tensor:
    brightness_delta = float(cfg["brightness_delta"])
    noise_std = float(cfg["noise_std"])
    if brightness_delta > 0:
        delta = torch.empty(curr.shape[0], 1, 1, 1, device=curr.device).uniform_(
            -brightness_delta,
            brightness_delta,
        )
        curr = curr + delta
    if noise_std > 0:
        curr = curr + torch.randn_like(curr) * noise_std
    return curr.clamp(0.0, 1.0)


def train_epoch(model, loader, optimizer, device, cfg):
    model.train()
    loss_cfg = cfg["loss"]
    motion_cfg = cfg["synthetic_motion"]
    totals = {"loss": 0.0, "affine": 0.0, "photo": 0.0, "ssim": 0.0}
    batches = 0

    for batch_index, prev in enumerate(loader, start=1):
        prev = prev.to(device, non_blocking=True)
        target = random_affine(prev.shape[0], device, motion_cfg)
        curr = warp_tensor(prev, invert_affine(target))
        curr = augment_current(curr, motion_cfg)

        pred = model(prev, curr)
        stabilized = warp_tensor(curr, pred)
        identity = torch.tensor(
            [1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
            device=device,
            dtype=pred.dtype,
        ).unsqueeze(0)

        affine_loss = F.mse_loss(pred, target)
        photo_loss = F.l1_loss(stabilized, prev)
        ssim_value = ssim_loss(stabilized, prev)
        identity_loss = F.mse_loss(pred, identity.expand_as(pred))
        loss = (
            float(loss_cfg["supervised_affine"]) * affine_loss
            + float(loss_cfg["photometric"]) * photo_loss
            + float(loss_cfg["ssim"]) * ssim_value
            + float(loss_cfg["identity_regularization"]) * identity_loss
        )

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        totals["loss"] += float(loss.detach().cpu())
        totals["affine"] += float(affine_loss.detach().cpu())
        totals["photo"] += float(photo_loss.detach().cpu())
        totals["ssim"] += float(ssim_value.detach().cpu())
        batches += 1

        log_every = int(cfg["train"]["log_every"])
        if log_every > 0 and batch_index % log_every == 0:
            print(
                f"batch {batch_index:05d} "
                f"loss {totals['loss'] / batches:.5f} "
                f"affine {totals['affine'] / batches:.5f} "
                f"photo {totals['photo'] / batches:.5f} "
                f"ssim {totals['ssim'] / batches:.5f}"
            )

    return {key: value / max(batches, 1) for key, value in totals.items()}


def save_checkpoint(path: Path, model, optimizer, epoch: int, cfg: Dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "epoch": epoch,
            "config": cfg,
        },
        path,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Train TinyStab on ordinary videos")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    args = parser.parse_args()
    cfg = load_config(args.config)

    seed = int(cfg["train"]["seed"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    device = resolve_device(cfg["train"]["device"])
    video_paths = scan_videos(cfg["data"]["roots"], cfg["data"]["extensions"])
    print(f"found {len(video_paths)} training videos")
    for path in video_paths[:8]:
        print(f"  {path}")
    if len(video_paths) > 8:
        print(f"  ... {len(video_paths) - 8} more")

    dataset = RandomVideoFrameDataset(
        video_paths=video_paths,
        samples_per_epoch=int(cfg["data"]["samples_per_epoch"]),
        min_frame=int(cfg["data"].get("min_frame", 0)),
    )
    loader = DataLoader(
        dataset,
        batch_size=int(cfg["train"]["batch_size"]),
        shuffle=False,
        num_workers=int(cfg["train"]["num_workers"]),
        pin_memory=device.type == "cuda",
        drop_last=True,
    )

    model = TinyStabAffineNet(*MODEL_SIZE).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(cfg["train"]["learning_rate"]),
        weight_decay=float(cfg["train"]["weight_decay"]),
    )

    start_epoch = 1
    resume = cfg["train"].get("resume")
    if resume:
        checkpoint = torch.load(resume, map_location=device)
        model.load_state_dict(checkpoint["model"])
        if "optimizer" in checkpoint:
            optimizer.load_state_dict(checkpoint["optimizer"])
        start_epoch = int(checkpoint.get("epoch", 0)) + 1
        print(f"resumed {resume!r} at epoch {start_epoch}")

    output = Path(cfg["train"]["output"])
    if not output.is_absolute():
        output = Path(__file__).resolve().parent / output

    for epoch in range(start_epoch, int(cfg["train"]["epochs"]) + 1):
        start = time.perf_counter()
        stats = train_epoch(model, loader, optimizer, device, cfg)
        elapsed = time.perf_counter() - start
        print(
            f"epoch {epoch:03d} "
            f"loss {stats['loss']:.5f} "
            f"affine {stats['affine']:.5f} "
            f"photo {stats['photo']:.5f} "
            f"ssim {stats['ssim']:.5f} "
            f"time {elapsed:.1f}s"
        )

        save_every = int(cfg["train"]["save_every_epochs"])
        if save_every > 0 and epoch % save_every == 0:
            save_checkpoint(output, model, optimizer, epoch, cfg)
            print(f"saved {output}")


if __name__ == "__main__":
    main()
