"""One training loop and one set of augmentations, so that all models are compared fairly."""

import copy
import math
import time
from collections import deque
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import f1_score
from torch import nn

from src.data import Photos


def batches(photos: Photos, size: int, rng=None) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Batches of images and class numbers, shuffled if there is an `rng`.

    Four threads read ahead from the disk, so the GPU does not have to wait.
    """
    order = np.arange(len(photos)) if rng is None else rng.permutation(len(photos))
    waiting = deque()
    with ThreadPoolExecutor(4) as pool:
        for start in range(0, len(order), size):
            rows = order[start : start + size]
            waiting.append((pool.submit(photos.__getitem__, rows), photos.y[rows]))
            if len(waiting) > 8:
                images, y = waiting.popleft()
                yield images.result(), y
        for images, y in waiting:
            yield images.result(), y


def as_input(images, side: int, device="cpu") -> torch.Tensor:
    """uint8 images (n x 256 x 256 x 3) to the floats from 0 to 1 that the models take."""
    x = torch.as_tensor(np.ascontiguousarray(images)).to(device, non_blocking=True)
    x = x.permute(0, 3, 1, 2).float() / 255
    return F.interpolate(x, (side, side), mode="bilinear", antialias=True)


def augment(x: torch.Tensor, degrees=30.0, zoom=0.25, jitter=0.3) -> torch.Tensor:
    """Flip, turn, zoom and recolour every image of a batch by its own random amount.

    A leaf has no fixed up, down, left or right, so both flips are fine. We change brightness,
    contrast and saturation, but not the hue: yellow or brown instead of green is the symptom.
    """
    n = len(x)

    def between(low, high, shape=(n,)):
        return torch.rand(shape, device=x.device) * (high - low) + low

    def coin():
        return (torch.rand(n, device=x.device) < 0.5).float() * 2 - 1

    angle, scale = between(-1, 1) * math.radians(degrees), between(1 - zoom, 1 + zoom / 3)
    cos, sin = torch.cos(angle) * scale, torch.sin(angle) * scale
    flip_x, flip_y, zero = coin(), coin(), torch.zeros(n, device=x.device)
    theta = torch.stack(
        [
            torch.stack([cos * flip_x, -sin * flip_y, zero], dim=1),
            torch.stack([sin * flip_x, cos * flip_y, zero], dim=1),
        ],
        dim=1,
    )
    grid = F.affine_grid(theta, x.shape, align_corners=False)
    x = F.grid_sample(x, grid, padding_mode="reflection", align_corners=False)

    bright, contrast, saturation = (between(1 - jitter, 1 + jitter, (n, 1, 1, 1)) for _ in range(3))
    x = x * bright
    mean = x.mean((1, 2, 3), keepdim=True)
    x = (x - mean) * contrast + mean
    grey = x.mean(1, keepdim=True)
    return ((x - grey) * saturation + grey).clamp(0, 1)


def class_weights(y: np.ndarray, classes: int) -> torch.Tensor:
    """Mistakes on rare classes cost more. The largest class has 35 times the smallest one's photos.

    The square root keeps the few photos of a rare class from dominating the training.
    """
    weight = 1 / np.sqrt(np.bincount(y, minlength=classes))
    return torch.tensor(weight / weight.mean(), dtype=torch.float32)


@torch.inference_mode()
def predict(model: nn.Module, photos: Photos, batch_size=64) -> np.ndarray:
    """Probabilities, one row per photo. No augmentation, no dropout."""
    device = next(model.parameters()).device
    model.eval()
    out = []
    for images, _ in batches(photos, batch_size):
        with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            scores = model(as_input(images, model.side, device))
        out.append(scores.float().softmax(1).cpu())
    return torch.cat(out).numpy()


def fit(model, train: Photos, val: Photos, *, epochs, batch_size, lr, patience, seed=42) -> dict:
    """Train the weights that are not frozen, in fp16 on a GPU. Keep the best epoch.

    "Best" is the macro-F1 on the validation split: every class counts the same, however rare.
    """
    device = next(model.parameters()).device
    use_fp16 = device.type == "cuda"
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    weights = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(weights, lr=lr, weight_decay=1e-2)
    steps = math.ceil(len(train) / batch_size)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=lr, total_steps=epochs * steps)
    scaler = torch.amp.GradScaler(device.type, enabled=use_fp16)
    balance = class_weights(train.y, len(np.unique(train.y))).to(device)

    history = {"train_loss": [], "val_loss": [], "val_accuracy": [], "val_f1": []}
    best_f1, best_epoch, best_state = -1.0, 0, None
    start = time.perf_counter()
    for epoch in range(1, epochs + 1):
        model.train()
        total = torch.zeros((), device=device)
        for images, y in batches(train, batch_size, rng):
            x = augment(as_input(images, model.side, device))
            with torch.autocast(device.type, dtype=torch.float16, enabled=use_fp16):
                loss = F.cross_entropy(model(x), torch.as_tensor(y, device=device), weight=balance)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            schedule.step()
            total += loss.detach()

        probs = predict(model, val)
        guess = probs.argmax(1)
        history["train_loss"].append(total.item() / steps)
        history["val_loss"].append(
            float(-np.log(np.maximum(probs[np.arange(len(val)), val.y], 1e-7)).mean())
        )
        history["val_accuracy"].append(float((guess == val.y).mean()))
        history["val_f1"].append(float(f1_score(val.y, guess, average="macro")))
        note = ""
        if history["val_f1"][-1] > best_f1:
            best_f1, best_epoch, note = history["val_f1"][-1], epoch, "  <- best so far"
            best_state = copy.deepcopy(model.state_dict())
        print(
            f"epoch {epoch:2}  train loss {history['train_loss'][-1]:.3f}  "
            f"val loss {history['val_loss'][-1]:.3f}  accuracy {history['val_accuracy'][-1]:.2%}  "
            f"macro-F1 {history['val_f1'][-1]:.4f}  {time.perf_counter() - start:4.0f} s{note}"
        )
        if epoch - best_epoch >= patience:
            print("early stop")
            break
    model.load_state_dict(best_state)
    model.eval()
    print(f"kept epoch {best_epoch}")
    return history | {"best_epoch": best_epoch}
