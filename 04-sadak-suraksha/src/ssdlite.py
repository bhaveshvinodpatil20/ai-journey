"""The baseline: SSDLite with a MobileNetV3 backbone, from torchvision (BSD-3-Clause).

It starts from weights that already find the 80 everyday things of COCO.
`notebooks/01_ssdlite.ipynb` trains it and explains anchors, IoU and non-maximum suppression.
"""

import copy
import math
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torchvision.models.detection.anchor_utils import DefaultBoxGenerator
from torchvision.models.detection.ssd import SSD
from torchvision.models.detection.ssdlite import (
    SSDLite320_MobileNet_V3_Large_Weights,
    ssdlite320_mobilenet_v3_large,
)

from src.data import Photo, batches
from src.labels import DAMAGE
from src.metrics import Boxes, detection_scores

SIDE = 320
NAME = "sadak-suraksha-ssdlite"
# The size of the anchors on the six grids, as a share of the photo. torchvision starts at 0.2,
# which is larger than most of our damage. Notebook 01 shows how we chose these.
SCALES = [0.08, 0.18, 0.33, 0.5, 0.7, 0.9, 1.0]
RATIOS = [2, 5]  # how many times wider than tall, and the other way round. A transverse crack is 5
MIN_NEGATIVES = 12


class RoadSSD(SSD):
    """torchvision's SSD, with one change: it also learns from roads without damage.

    The original compares three background anchors with every damaged one. A clean road has no
    damaged ones, so it would count three times zero: nothing. We take at least MIN_NEGATIVES.
    """

    def compute_loss(
        self,
        targets: list[dict[str, Tensor]],
        head_outputs: dict[str, Tensor],
        anchors: list[Tensor],
        matched_idxs: list[Tensor],
    ) -> dict[str, Tensor]:
        matched = torch.stack(matched_idxs)  # photo x anchor: which real box, or -1 for none
        damage = matched >= 0
        wanted = torch.zeros_like(matched)  # class 0 is the background
        for i, target in enumerate(targets):
            wanted[i, damage[i]] = target["labels"][matched[i, damage[i]]]
        real = torch.cat([t["boxes"][m[m >= 0]] for t, m in zip(targets, matched, strict=True)])
        shifts = self.box_coder.encode_single(real, torch.stack(anchors)[damage])
        box_loss = F.smooth_l1_loss(
            head_outputs["bbox_regression"][damage], shifts, reduction="sum"
        )

        logits = head_outputs["cls_logits"]
        class_loss = F.cross_entropy(logits.flatten(0, 1), wanted.flatten(), reduction="none")
        class_loss = class_loss.view_as(matched)
        negatives = (self.neg_to_pos_ratio * damage.sum(1, keepdim=True)).clamp(min=MIN_NEGATIVES)
        # Of the background anchors, only the ones that look most like damage count.
        rank = class_loss.masked_fill(damage, -math.inf).argsort(1, descending=True).argsort(1)
        count = damage.sum().clamp(min=1)
        return {
            "boxes": box_loss / count,
            "classes": class_loss[damage | (rank < negatives)].sum() / count,
        }


def build(pretrained=False) -> RoadSSD:
    """SSDLite for the background and our four classes."""
    weights = SSDLite320_MobileNet_V3_Large_Weights.COCO_V1 if pretrained else None
    coco = ssdlite320_mobilenet_v3_large(weights=weights, weights_backbone=None)
    classes = len(DAMAGE) + 1
    anchors = DefaultBoxGenerator([RATIOS] * 6, scales=SCALES)
    # Only the last layer of the class head depends on the classes: replace it, keep the rest.
    coco.head.classification_head.num_columns = classes
    for block, count in zip(
        coco.head.classification_head.module_list, anchors.num_anchors_per_location(), strict=True
    ):
        block[1] = nn.Conv2d(block[1].in_channels, classes * count, 1)
        nn.init.normal_(block[1].weight, std=0.03)
        nn.init.zeros_(block[1].bias)
    return RoadSSD(
        coco.backbone,
        anchors,
        (SIDE, SIDE),
        classes,
        image_mean=[0.5] * 3,
        image_std=[0.5] * 3,
        head=coco.head,
        score_thresh=0.01,
        nms_thresh=0.5,
        detections_per_img=100,
        topk_candidates=200,
    )


def anchor_boxes(scales=SCALES, ratios=RATIOS) -> np.ndarray:
    """All 3,234 anchors as shares of the photo, n x 4."""
    generator = DefaultBoxGenerator([ratios] * 6, scales=scales)
    grids = [[n, n] for n in (20, 10, 5, 3, 2, 1)]
    boxes = generator._grid_default_boxes(grids, [SIDE, SIDE])
    return torch.cat([boxes[:, :2] - boxes[:, 2:] / 2, boxes[:, :2] + boxes[:, 2:] / 2], 1).numpy()


def to_tensor(pixels: np.ndarray, device) -> Tensor:
    """n x side x side x 3 numbers from 0 to 255 -> n x 3 x side x side from 0 to 1."""
    x = torch.from_numpy(pixels).to(device, non_blocking=True)
    return x.permute(0, 3, 1, 2).float() / 255


@torch.inference_mode()
def predict(model: RoadSSD, photos: list[Photo], batch_size=64) -> list[Boxes]:
    device = next(model.parameters()).device
    model.eval()
    out = []
    for pixels, _ in batches(photos, SIDE, batch_size):
        with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            found = model(list(to_tensor(pixels, device)))
        for one in found:
            xyxy, label, score = (
                one[k].float().cpu().numpy() for k in ("boxes", "labels", "scores")
            )
            out.append(Boxes(xyxy / SIDE, label.astype(int) - 1, score))
    return out


def fit(
    model: RoadSSD, train: list[Photo], val: list[Photo], *, epochs, batch_size, lr, seed=42
) -> dict:
    """Train in fp16 on a GPU. Keep the epoch with the best mAP@0.5 on the validation photos."""
    device = next(model.parameters()).device
    use_fp16 = device.type == "cuda"
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    steps = math.ceil(len(train) / batch_size)
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=lr, total_steps=epochs * steps, pct_start=0.15
    )
    scaler = torch.amp.GradScaler(device.type, enabled=use_fp16)
    history = {"loss_boxes": [], "loss_classes": [], "map50": [], "map": []}
    best, best_state, start = -1.0, None, time.perf_counter()
    for epoch in range(1, epochs + 1):
        model.train()
        total = torch.zeros(2, device=device)
        for pixels, boxes in batches(train, SIDE, batch_size, rng):
            targets = [
                {
                    "boxes": torch.from_numpy(b.xyxy * SIDE).to(device),
                    "labels": torch.from_numpy(b.label + 1).to(device),
                }
                for b in boxes
            ]
            with torch.autocast(device.type, dtype=torch.float16, enabled=use_fp16):
                losses = model(list(to_tensor(pixels, device)), targets)
            scaler.scale(losses["boxes"] + losses["classes"]).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            schedule.step()
            total += torch.stack([losses["boxes"], losses["classes"]]).detach()
        scores = detection_scores([photo.boxes for photo in val], predict(model, val))
        for key, value in zip(
            ("loss_boxes", "loss_classes"), (total / steps).tolist(), strict=True
        ):
            history[key].append(value)
        for key in ("map50", "map"):
            history[key].append(scores[key])
        note = ""
        if scores["map50"] > best:
            best, note = scores["map50"], "  <- best so far"
            best_state = copy.deepcopy(model.state_dict())
        print(
            f"epoch {epoch:2}  loss: boxes {history['loss_boxes'][-1]:.3f}, "
            f"classes {history['loss_classes'][-1]:.3f}  mAP@0.5 {scores['map50']:.3f}  "
            f"mAP@0.5:0.95 {scores['map']:.3f}  {time.perf_counter() - start:5.0f} s{note}",
            flush=True,
        )
    model.load_state_dict(best_state)
    model.eval()
    return history
