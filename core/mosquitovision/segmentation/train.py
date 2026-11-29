"""Data, metrics and training loop of the segmentation experiment (used by notebooks/05_unet_segmentation.ipynb)."""
from __future__ import annotations

import json
import random
import time
from pathlib import Path
from typing import Callable, Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageEnhance
from scipy import ndimage
from torch.utils.data import DataLoader, Dataset

from .unet import MEAN, STD, UNet, loss_fn


# ------------------------------------------------------------------------------------------------ data
def letterbox(image: Image.Image, size: int, resample) -> Image.Image:
    """Resize so the longest side is `size`, then pad to a square (bottom and right), keeping the shape."""
    scale = size / max(image.size)
    small = image.resize((max(1, round(image.width * scale)), max(1, round(image.height * scale))), resample)
    out = Image.new(image.mode, (size, size), 0)
    out.paste(small, (0, 0))
    return out


def augment(image: Image.Image, mask: Image.Image, rng: random.Random) -> Tuple[Image.Image, Image.Image]:
    """Same flips, rotation, zoom and shift for photo and mask; brightness, contrast and colour for the photo only."""
    for op in (Image.FLIP_LEFT_RIGHT, Image.FLIP_TOP_BOTTOM, Image.TRANSPOSE):
        if rng.random() < 0.5:
            image, mask = image.transpose(op), mask.transpose(op)
    angle, zoom = rng.uniform(-30, 30), rng.uniform(0.8, 1.25)
    side = image.width
    shift = (rng.uniform(-0.08, 0.08) * side, rng.uniform(-0.08, 0.08) * side)
    c, s = np.cos(np.radians(angle)) / zoom, np.sin(np.radians(angle)) / zoom
    mid = side / 2
    # maps each output pixel to the input pixel it is taken from
    matrix = (c, -s, mid - c * mid + s * mid + shift[0], s, c, mid - s * mid - c * mid + shift[1])
    image = image.transform(image.size, Image.AFFINE, matrix, resample=Image.BILINEAR)
    mask = mask.transform(mask.size, Image.AFFINE, matrix, resample=Image.NEAREST)
    for enhancer in (ImageEnhance.Brightness, ImageEnhance.Contrast, ImageEnhance.Color):
        image = enhancer(image).enhance(rng.uniform(0.75, 1.25))
    return image, mask


def to_tensor(image: Image.Image) -> torch.Tensor:
    x = torch.from_numpy(np.asarray(image, np.float32).copy() / 255).permute(2, 0, 1)
    return (x - torch.tensor(MEAN)[:, None, None]) / torch.tensor(STD)[:, None, None]


def read_mask(path: Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("L")) > 127


class Masks(Dataset):
    def __init__(self, folder: Path, ids: Sequence[str], size: int, train: bool, seed: int = 0):
        self.folder, self.ids, self.size, self.train, self.seed, self.epoch = Path(folder), list(ids), size, train, seed, 0

    def __len__(self) -> int:
        return len(self.ids)

    def __getitem__(self, i: int):
        mask_id = self.ids[i]
        image = letterbox(Image.open(self.folder / "images" / f"{mask_id}.jpg").convert("RGB"), self.size,
                          Image.BILINEAR)
        mask = letterbox(Image.open(self.folder / "masks" / f"{mask_id}.png").convert("L"), self.size, Image.NEAREST)
        if self.train:
            image, mask = augment(image, mask, random.Random(f"{self.seed}-{self.epoch}-{mask_id}"))
        return to_tensor(image), torch.from_numpy((np.asarray(mask) > 127).astype(np.float32))[None]


# ------------------------------------------------------------------------------------------------ metrics
def boundary(mask: np.ndarray) -> np.ndarray:
    return mask & ~ndimage.binary_erosion(mask)


def scores(predicted: np.ndarray, reference: np.ndarray, tolerance: float = 2.0) -> Dict[str, float]:
    """IoU and Dice (overlap), and boundary F-score: how much of each outline lies within `tolerance` pixels of the
    other. The last one notices missing thin legs and rough edges better than overlap does."""
    p, t = predicted.astype(bool), reference.astype(bool)
    inter, union, total = (p & t).sum(), (p | t).sum(), p.sum() + t.sum()
    out = {"iou": float(inter / union) if union else 1.0, "dice": float(2 * inter / total) if total else 1.0}
    bp, bt = boundary(p), boundary(t)
    if not bp.any() or not bt.any():
        out["boundary_f"] = float(not bp.any() and not bt.any())
        return out
    precision = float((ndimage.distance_transform_edt(~bt)[bp] <= tolerance).mean())
    recall = float((ndimage.distance_transform_edt(~bp)[bt] <= tolerance).mean())
    out["boundary_f"] = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return out


def box_mask(shape: Tuple[int, int], box: Sequence[float]) -> np.ndarray:
    """The simplest baseline: call everything inside the dataset's bounding box mosquito."""
    out = np.zeros(shape, bool)
    x0, y0, x1, y1 = (int(round(float(v))) for v in box)
    out[max(0, y0):y1, max(0, x0):x1] = True
    return out


def mean_interval(values: Sequence[float], seed: int = 42, repeats: int = 2000) -> Tuple[float, float, float]:
    """Mean and a 95 % bootstrap interval over photos."""
    v = np.asarray(values, float)
    rng = np.random.default_rng(seed)
    means = v[rng.integers(0, len(v), (repeats, len(v)))].mean(1)
    return float(v.mean()), float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


@torch.no_grad()
def predict(model: torch.nn.Module, image: Image.Image, size: int, device: str) -> np.ndarray:
    """Probability map at the photo's own size."""
    x = to_tensor(letterbox(image.convert("RGB"), size, Image.BILINEAR))[None].to(device)
    p = torch.sigmoid(model(x))[0, 0].float().cpu().numpy()
    scale = size / max(image.size)
    w, h = max(1, round(image.width * scale)), max(1, round(image.height * scale))
    return np.asarray(Image.fromarray(p[:h, :w]).resize(image.size, Image.BILINEAR))


# ------------------------------------------------------------------------------------------------ training
def train_one(folder: Path, train_ids: List[str], val_ids: List[str], out: Path, seed: int, size: int = 512,
              epochs: int = 60, batch: int = 8, lr: float = 3e-4, device: str = "cuda", pretrained: bool = True,
              workers: int = 2, say: Callable[[str], None] = print) -> Path:
    """Train one seed. `last.pt` is written after every epoch, so an interrupted run continues; `best.pt` is the
    epoch with the highest validation Dice. The test photos are never touched here."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    best_path, last_path, done = out / "best.pt", out / "last.pt", out / "done.json"
    if done.is_file() and best_path.is_file():
        say(f"seed {seed}: already finished")
        return best_path
    torch.manual_seed(seed)
    model = UNet(pretrained).to(device)
    optimiser = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, epochs)
    scaler = torch.amp.GradScaler(enabled=device == "cuda")
    start, best, history = 0, -1.0, []
    if last_path.is_file():
        state = torch.load(last_path, map_location=device, weights_only=True)
        model.load_state_dict(state["model"])
        optimiser.load_state_dict(state["optimiser"])
        schedule.load_state_dict(state["schedule"])
        scaler.load_state_dict(state["scaler"])
        start, best, history = state["epoch"], state["best"], state["history"]
        say(f"seed {seed}: resuming after epoch {start}")
    data = Masks(folder, train_ids, size, train=True, seed=seed)
    check = DataLoader(Masks(folder, val_ids, size, train=False), batch_size=batch)
    for epoch in range(start, epochs):
        t0 = time.time()
        data.epoch = epoch                       # new random augmentations each epoch (workers are re-created)
        order = torch.Generator().manual_seed(seed * 1000 + epoch)
        loader = DataLoader(data, batch_size=batch, shuffle=True, num_workers=workers, generator=order,
                            drop_last=len(data) % batch == 1)     # batch normalisation needs more than one photo
        model.train()
        total, seen = 0.0, 0
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            optimiser.zero_grad(set_to_none=True)
            with torch.autocast(device, enabled=device == "cuda"):
                logits = model(x)
            loss = loss_fn(logits.float(), y)
            scaler.scale(loss).backward()
            scaler.step(optimiser)
            scaler.update()
            total, seen = total + float(loss.detach()) * len(x), seen + len(x)
        schedule.step()
        model.eval()
        dice: List[float] = []
        with torch.no_grad():
            for x, y in check:
                p = (model(x.to(device)) > 0).float().cpu()
                dice += ((2 * (p * y).sum((1, 2, 3)) + 1e-6) / (p.sum((1, 2, 3)) + y.sum((1, 2, 3)) + 1e-6)).tolist()
        val = float(np.mean(dice))
        history.append({"epoch": epoch + 1, "train_loss": total / seen, "val_dice": val})
        if val > best:
            best = val
            torch.save({"model": model.state_dict(), "epoch": epoch + 1, "val_dice": val, "size": size}, best_path)
        torch.save({"model": model.state_dict(), "optimiser": optimiser.state_dict(), "schedule": schedule.state_dict(),
                    "scaler": scaler.state_dict(), "epoch": epoch + 1, "best": best, "history": history}, last_path)
        say(f"seed {seed} epoch {epoch + 1}/{epochs} loss {total / seen:.3f} val dice {val:.3f} "
            f"({time.time() - t0:.0f} s)")
    pd.DataFrame(history).to_csv(out / "history.csv", index=False)
    done.write_text(json.dumps({"epochs": epochs, "best_val_dice": best}))
    last_path.unlink(missing_ok=True)            # large, and not needed once the run is finished
    return best_path
