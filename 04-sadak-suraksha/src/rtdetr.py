"""The challenger: RT-DETRv2 with an R18 backbone, from Hugging Face Transformers (Apache-2.0).

A detector without anchors and without non-maximum suppression. It starts from weights that already
find the 80 everyday things of COCO. `notebooks/02_rtdetr.ipynb` trains it and explains the idea.
"""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset
from transformers import (
    RTDetrImageProcessor,
    RTDetrResNetConfig,
    RTDetrV2Config,
    RTDetrV2ForObjectDetection,
    Trainer,
    TrainingArguments,
)

from src.data import WORKERS, Photo, batches, read
from src.labels import NAMES
from src.metrics import Boxes, detection_scores

SIDE = 512  # the original uses 640. At 512 a training step is faster and needs less memory
NAME = "sadak-suraksha-rtdetr"
COCO = "PekingU/rtdetr_v2_r18vd"
COCO_COMMIT = "5650961749fa93567c0d46fc7f43ea4f9e914107"


def build(pretrained=False) -> RTDetrV2ForObjectDetection:
    names = dict(enumerate(NAMES))
    labels = {"id2label": names, "label2id": {name: i for i, name in names.items()}}
    if pretrained:
        return RTDetrV2ForObjectDetection.from_pretrained(
            COCO, revision=COCO_COMMIT, ignore_mismatched_sizes=True, **labels
        )
    backbone = RTDetrResNetConfig(
        embedding_size=64,
        hidden_sizes=[64, 128, 256, 512],
        depths=[2, 2, 2, 2],
        layer_type="basic",
        out_features=["stage2", "stage3", "stage4"],
    )
    config = RTDetrV2Config(
        backbone_config=backbone,
        encoder_in_channels=[128, 256, 512],
        decoder_layers=3,
        hidden_expansion=0.5,
        **labels,
    )
    return RTDetrV2ForObjectDetection(config)


def save(model: RTDetrV2ForObjectDetection, folder: Path) -> None:
    """The network, its settings and the image processor, so that Transformers can open them."""
    model.save_pretrained(folder)
    build_processor().save_pretrained(folder)


def load_model(folder) -> RTDetrV2ForObjectDetection:
    return RTDetrV2ForObjectDetection.from_pretrained(folder).eval()


def build_processor() -> RTDetrImageProcessor:
    """Turns photos and COCO annotations into what the network wants, and its answers into boxes."""
    return RTDetrImageProcessor(size={"height": SIDE, "width": SIDE}, do_normalize=False)


def to_coco(boxes: Boxes, image_id: int, side=SIDE) -> dict:
    """The boxes of one photo in the COCO format: [left, top, width, height] in pixels."""
    corners = boxes.xyxy * side
    sizes = corners[:, 2:] - corners[:, :2]
    return {
        "image_id": image_id,
        "annotations": [
            {
                "image_id": image_id,
                "category_id": int(label),
                "bbox": [*corner.tolist(), *size.tolist()],
                "area": float(size.prod()),
                "iscrowd": 0,
            }
            for corner, size, label in zip(corners[:, :2], sizes, boxes.label, strict=True)
        ],
    }


class CocoRoads(Dataset):
    """Road photos with COCO annotations. With a `seed` they are changed at random, for training."""

    def __init__(self, photos: list[Photo], processor: RTDetrImageProcessor, seed=None):
        self.photos, self.processor = photos, processor
        self.rng = None if seed is None else np.random.default_rng(seed)
        self.pool = None  # made when first needed: it can't be sent to another process

    def __len__(self) -> int:
        return len(self.photos)

    def __getitems__(self, rows: list[int]) -> list[dict]:
        """A whole batch at once, so that threads can share the work."""
        self.pool = self.pool or ThreadPoolExecutor(WORKERS)
        seeds = self.rng.spawn(len(rows)) if self.rng else [None] * len(rows)
        work = self.pool.map(lambda i, rng: read(self.photos[i], SIDE, rng), rows, seeds)
        pixels, boxes = zip(*work, strict=True)
        ready = self.processor(
            images=list(pixels),
            annotations=[to_coco(b, i) for i, b in zip(rows, boxes, strict=True)],
            return_tensors="pt",
        )
        return [
            {"pixel_values": x, "labels": y}
            for x, y in zip(ready["pixel_values"], ready["labels"], strict=True)
        ]

    def __getitem__(self, i: int) -> dict:
        return self.__getitems__([i])[0]


def collate(examples: list[dict]) -> dict:
    return {
        "pixel_values": torch.stack([example["pixel_values"] for example in examples]),
        "labels": [dict(example["labels"]) for example in examples],
    }


@torch.inference_mode()
def predict(model: RTDetrV2ForObjectDetection, photos: list[Photo], batch_size=16) -> list[Boxes]:
    """No non-maximum suppression here: the network gives each damage only one box by itself."""
    device = next(model.parameters()).device
    processor = build_processor()
    model.eval()
    out = []
    for pixels, _ in batches(photos, SIDE, batch_size):
        x = torch.from_numpy(pixels).to(device).permute(0, 3, 1, 2).float() / 255
        with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            answer = model(pixel_values=x)
        answer.logits, answer.pred_boxes = answer.logits.float(), answer.pred_boxes.float()
        for one in processor.post_process_object_detection(
            answer, threshold=0.01, target_sizes=[(1, 1)] * len(pixels)
        ):
            xyxy, label, score = (one[k].cpu().numpy() for k in ("boxes", "labels", "scores"))
            out.append(Boxes(xyxy, label, score))
    return out


class RoadTrainer(Trainer):
    """The usual Trainer, but it judges each epoch with the same mAP as the baseline.

    It saves the best epoch itself, in `best`. The option `load_best_model_at_end` goes wrong here:
    Transformers 5.27 saves RT-DETRv2 under older weight names and doesn't translate them back when
    the Trainer loads them, so most of the network would silently keep its last weights.
    """

    def __init__(self, *args, val: list[Photo], **kwargs):
        super().__init__(*args, eval_dataset=val, **kwargs)
        self.val, self.best = val, Path(self.args.output_dir) / "best"
        self.best_map50 = -1.0

    def evaluate(self, *args, **kwargs) -> dict[str, float]:
        scores = detection_scores([p.boxes for p in self.val], predict(self.model, self.val))
        metrics = {"eval_map50": scores["map50"], "eval_map": scores["map"]}
        if scores["map50"] > self.best_map50:
            self.best_map50 = scores["map50"]
            save(self.model, self.best)
        torch.cuda.empty_cache()  # or training goes on with too little memory, and gets slow
        self.log(metrics)
        self.control = self.callback_handler.on_evaluate(
            self.args, self.state, self.control, metrics
        )
        return metrics


def make_trainer(
    model: RTDetrV2ForObjectDetection,
    train: list[Photo],
    val: list[Photo],
    folder: Path,
    *,
    epochs,
    batch_size,
    accumulate,
    lr,
    seed=42,
) -> RoadTrainer:
    """The new parts learn fast, the pre-trained backbone ten times slower."""
    slow = [p for n, p in model.named_parameters() if p.requires_grad and "backbone" in n]
    fast = [p for n, p in model.named_parameters() if p.requires_grad and "backbone" not in n]
    optimizer = torch.optim.AdamW(
        [{"params": fast, "lr": lr}, {"params": slow, "lr": lr / 10}], weight_decay=1e-4
    )
    steps = epochs * -(-len(train) // (batch_size * accumulate))
    arguments = TrainingArguments(
        output_dir=str(folder),
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        gradient_accumulation_steps=accumulate,
        fp16=torch.cuda.is_available(),
        max_grad_norm=0.1,
        lr_scheduler_type="cosine",
        warmup_steps=min(300, steps // 10),
        eval_strategy="epoch",
        save_strategy="no",
        dataloader_num_workers=1,  # one process that reads ahead, with threads inside
        dataloader_prefetch_factor=4,
        dataloader_persistent_workers=True,
        logging_steps=max(1, steps // 30),
        remove_unused_columns=False,
        disable_tqdm=True,
        report_to="none",
        seed=seed,
    )
    return RoadTrainer(
        model=model,
        args=arguments,
        train_dataset=CocoRoads(train, build_processor(), seed=seed),
        val=val,
        data_collator=collate,
        optimizers=(optimizer, None),
    )
