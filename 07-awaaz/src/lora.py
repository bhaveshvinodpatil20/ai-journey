"""Fine-tune Whisper small on Hindi with LoRA, on a free Colab GPU or one with 4 GB."""

import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import WhisperForConditionalGeneration, WhisperProcessor

from src.asr import OUTPUTS, SMALL, error_rates, transcribe
from src.data import SAMPLE_RATE

ADAPTER = OUTPUTS / "awaaz-whisper-small-hi-lora"
MERGED = OUTPUTS / "awaaz-whisper-small-hi"
MAX_SECONDS = 30  # Whisper doesn't hear the rest, so the text would not fit the sound
IGNORE = -100  # the loss skips these: they only fill short texts up


def build(rank: int = 32, name: str = SMALL, device: str = "cuda"):
    """Whisper with every weight frozen, plus small trainable matrices next to q and v."""
    processor = WhisperProcessor.from_pretrained(name, language="hi", task="transcribe")
    if device == "cuda" and torch.cuda.get_device_properties(0).total_memory < 6e9:
        # PyTorch's cache grew beyond 4 GB, and Windows then uses slow memory without a word. With
        # this limit PyTorch clears its own cache first.
        torch.cuda.set_per_process_memory_fraction(0.8)
    # The frozen weights can stay in fp16, which halves them. PEFT keeps its own in fp32.
    dtype = torch.float16 if device == "cuda" else torch.float32
    model = WhisperForConditionalGeneration.from_pretrained(name, dtype=dtype).to(device)
    model.generation_config.max_length = None
    # SpecAugment: hide a few pieces of the picture, so that it can't learn the clips by heart.
    model.config.apply_spec_augment = True
    model.config.mask_time_prob = 0.05
    model.config.mask_feature_prob = 0.05
    model.config.mask_feature_length = 10
    # Keep fewer numbers in memory and work them out again on the way back: slower, but it fits.
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    config = LoraConfig(
        r=rank, lora_alpha=2 * rank, lora_dropout=0.05, target_modules=["q_proj", "v_proj"]
    )
    return processor, get_peft_model(model, config)


def count_parameters(model) -> tuple[int, int]:
    """(trainable, all)"""
    sizes = [(p.numel(), p.requires_grad) for p in model.parameters()]
    return sum(n for n, trainable in sizes if trainable), sum(n for n, _ in sizes)


class Clips(torch.utils.data.Dataset):
    """The pictures of the sound (made once, kept in fp16: 0.5 MB each) and the tokens."""

    def __init__(self, processor, audios, texts):
        fits = [i for i, audio in enumerate(audios) if len(audio) <= MAX_SECONDS * SAMPLE_RATE]
        self.features = [
            processor(audios[i], sampling_rate=SAMPLE_RATE, return_tensors="np")
            .input_features[0]
            .astype(np.float16)
            for i in fits
        ]
        # The model puts <|startoftranscript|> in front by itself, so we leave it out here.
        self.labels = [processor.tokenizer(texts[i].strip()).input_ids[1:] for i in fits]

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        return self.features[i], self.labels[i]


def collate(batch) -> tuple[torch.Tensor, torch.Tensor]:
    features = torch.from_numpy(np.stack([picture for picture, _ in batch]))
    labels = torch.full((len(batch), max(len(ids) for _, ids in batch)), IGNORE)
    for row, (_, ids) in zip(labels, batch, strict=True):
        row[: len(ids)] = torch.tensor(ids)
    return features, labels


def learning_rate_at(step: int, steps: int, warmup: int) -> float:
    """The share of the full learning rate: a straight way up, then a cosine down to zero."""
    if step < warmup:
        return (step + 1) / warmup
    return 0.5 * (1 + math.cos(math.pi * (step - warmup) / max(1, steps - warmup)))


def _loss(model, features, labels):
    device = next(model.parameters()).device
    with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
        return model(input_features=features.to(device), labels=labels.to(device)).loss


@torch.inference_mode()
def average_loss(model, clips: Clips, batch_size: int) -> float:
    model.eval()
    loader = torch.utils.data.DataLoader(clips, batch_size, collate_fn=collate)
    losses = [(_loss(model, *batch).item(), len(batch[1])) for batch in loader]
    return sum(loss * n for loss, n in losses) / sum(n for _, n in losses)


def fine_tune(
    processor,
    model,
    train: Clips,
    dev: Clips,
    dev_audios,
    dev_texts,
    epochs: int = 4,
    batch_size: int = 8,
    accumulate: int = 2,
    learning_rate: float = 1e-3,
    warmup: int = 50,
    seed: int = 42,
    folder: Path = ADAPTER,
    max_steps: int | None = None,
) -> list[dict]:
    """Train, and keep the adapter of the epoch with the lowest WER on the dev clips."""
    torch.manual_seed(seed)
    loader = torch.utils.data.DataLoader(
        train, batch_size, shuffle=True, drop_last=True, collate_fn=collate,
        generator=torch.Generator().manual_seed(seed),
    )  # fmt: skip
    weights = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(weights, lr=learning_rate, weight_decay=0.01)
    scaler = torch.amp.GradScaler(enabled=weights[0].is_cuda)
    steps = epochs * (len(loader) // accumulate)
    history, step, best = [], 0, math.inf
    for epoch in range(1, epochs + 1):
        model.train()
        start, losses = time.perf_counter(), []
        for i, batch in enumerate(loader, start=1):
            loss = _loss(model, *batch)
            scaler.scale(loss / accumulate).backward()
            losses.append(loss.detach())
            if i % accumulate:
                continue
            for group in optimizer.param_groups:
                group["lr"] = learning_rate * learning_rate_at(step, steps, warmup)
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(weights, 1.0)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            step += 1
            if step == max_steps:
                return [{"loss": float(torch.stack(losses).mean())}]
        minutes = (time.perf_counter() - start) / 60
        row = {
            "epoch": epoch,
            "train_loss": float(torch.stack(losses).mean()),
            "dev_loss": average_loss(model, dev, batch_size),
            **error_rates(dev_texts, transcribe(processor, model, dev_audios, batch_size)),
            "minutes": minutes,
        }
        history.append(row)
        print({key: round(value, 3) for key, value in row.items()}, flush=True)
        if row["wer"] < best:
            best = row["wer"]
            model.save_pretrained(folder)
            processor.save_pretrained(folder)
    (folder / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    return history


def merge(adapter=ADAPTER, folder: Path = MERGED, name: str = SMALL) -> Path:
    """Add the small matrices into Whisper's own: the same answers, but it loads without PEFT."""
    # In fp32, so that the sum is exact; saved in fp16, half the size.
    base = WhisperForConditionalGeneration.from_pretrained(name, dtype=torch.float32)
    model = PeftModel.from_pretrained(base, adapter).merge_and_unload()
    model.config.apply_spec_augment = False
    model.half().save_pretrained(folder)
    WhisperProcessor.from_pretrained(name, language="hi", task="transcribe").save_pretrained(folder)
    return folder
