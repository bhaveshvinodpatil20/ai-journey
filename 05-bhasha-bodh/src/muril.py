"""Bhavesh's challenger: MuRIL, a BERT that has read Indian languages, taught our 60 intents."""

import time
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoModelForTokenClassification,
    AutoTokenizer,
    DataCollatorForTokenClassification,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
)

from src.data import clean
from src.labels import KEYS
from src.metrics import scores
from src.weights import OUTPUTS

BASE = "google/muril-base-cased"  # Apache-2.0
REVISION = "afd9f36c7923d54e97903922ff1b260d091d202f"
NAME = "bhasha-bodh-muril"
SLOTS_NAME = "bhasha-bodh-muril-slots"
MAX_LEN = 64  # pieces of words. The longest sentence in dev has fewer


def load_tokenizer(source: str | Path = BASE):
    return AutoTokenizer.from_pretrained(source, revision=REVISION if source == BASE else None)


def freeze_word_vectors(model: nn.Module) -> nn.Module:
    """Keep the word vectors as they are. They are 151 of the 238 million weights, one vector for
    each of 197,000 word pieces from 17 languages, and our sentences use only a few of them. With
    all of them in training, the model and AdamW's notes would not fit in 4 GB."""
    model.base_model.embeddings.word_embeddings.weight.requires_grad = False
    return model


def build_classifier() -> nn.Module:
    model = AutoModelForSequenceClassification.from_pretrained(
        BASE,
        revision=REVISION,
        num_labels=len(KEYS),
        id2label=dict(enumerate(KEYS)),
        label2id={key: i for i, key in enumerate(KEYS)},
        dtype=torch.float32,
    )
    return freeze_word_vectors(model)


def build_tagger(tags: Sequence[str]) -> nn.Module:
    """Without MuRIL's last layer. It makes all words of a sentence look nearly the same: their
    vectors have a cosine similarity of 0.97, against 0.34 one layer earlier. With it, our first
    training learned nothing but "no slot anywhere"."""
    model = AutoModelForTokenClassification.from_pretrained(
        BASE,
        revision=REVISION,
        num_hidden_layers=11,
        num_labels=len(tags),
        id2label=dict(enumerate(tags)),
        label2id={tag: i for i, tag in enumerate(tags)},
        dtype=torch.float32,
    )
    return freeze_word_vectors(model)


class Sentences(Dataset):
    """Sentences with their intent, cut into word pieces."""

    def __init__(self, texts: Sequence[str], labels: Sequence[int], tokenizer):
        self.x = tokenizer([clean(t) for t in texts], truncation=True, max_length=MAX_LEN)
        self.labels = [int(label) for label in labels]

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, i: int) -> dict:
        return {**{key: value[i] for key, value in self.x.items()}, "labels": self.labels[i]}


class TaggedSentences(Dataset):
    """Sentences with a tag for each word. Only the first piece of a word carries its tag."""

    def __init__(self, words: Sequence[list[str]], tags: Sequence[list[str]], names, tokenizer):
        number = {name: i for i, name in enumerate(names)}
        self.rows = []
        for sentence, marks in zip(words, tags, strict=True):
            x = tokenizer(sentence, is_split_into_words=True, truncation=True, max_length=MAX_LEN)
            labels, last = [], None
            for word in x.word_ids():
                first = word is not None and word != last
                labels.append(number[marks[word]] if first else -100)
                last = word
            self.rows.append({**x, "labels": labels})

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, i: int) -> dict:
        return self.rows[i]


def new_layer(name: str) -> bool:
    return name.startswith("classifier") or "pooler" in name


def intent_scores(answer) -> dict:
    return scores(answer.label_ids, answer.predictions.argmax(-1))


def fine_tune(
    model: nn.Module,
    tokenizer,
    train: Dataset,
    dev: Dataset,
    folder: Path,
    measure=intent_scores,
    best: str = "macro_f1",
    epochs: float = 10,
    lr: float = 1e-4,
    head_lr: float = 1e-3,
    batch_size: int = 16,
    accumulate: int = 2,
) -> Trainer:
    """fp16. Two batches of 16 make one step, as if it were a batch of 32. Keeps the best epoch.

    The new layers know nothing yet, so they learn faster (`head_lr`) than MuRIL itself (`lr`).
    """
    steps = -(-len(train) // (batch_size * accumulate)) * epochs
    settings = TrainingArguments(
        output_dir=str(folder / "checkpoints"),
        num_train_epochs=epochs,
        learning_rate=lr,
        warmup_steps=int(0.1 * steps),
        per_device_train_batch_size=batch_size,
        gradient_accumulation_steps=accumulate,
        per_device_eval_batch_size=128,
        fp16=torch.cuda.is_available(),
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=1,
        save_only_model=True,
        load_best_model_at_end=True,
        metric_for_best_model=best,
        logging_strategy="epoch",
        report_to="none",
        seed=0,
    )
    tagging = isinstance(train, TaggedSentences)
    collate = DataCollatorForTokenClassification if tagging else DataCollatorWithPadding
    learning = [(name, p) for name, p in model.named_parameters() if p.requires_grad]
    groups = [
        {"params": [p for name, p in learning if new_layer(name) == new], "lr": rate}
        for new, rate in ((False, lr), (True, head_lr))
    ]
    trainer = Trainer(
        model=model,
        args=settings,
        train_dataset=train,
        eval_dataset=dev,
        data_collator=collate(tokenizer),
        compute_metrics=measure,
        optimizers=(torch.optim.AdamW(groups, lr=lr, weight_decay=0.01), None),
    )
    trainer.train()
    return trainer


def save(trainer: Trainer, tokenizer, name: str) -> Path:
    folder = OUTPUTS / name
    trainer.model.save_pretrained(folder)
    tokenizer.save_pretrained(folder)
    return folder


@torch.inference_mode()
def predict(model: nn.Module, tokenizer, texts: Sequence[str], batch: int = 64) -> np.ndarray:
    """One row of 60 probabilities for each sentence."""
    model.eval()
    rows = []
    for start in range(0, len(texts), batch):
        x = tokenizer(
            [clean(t) for t in texts[start : start + batch]],
            truncation=True,
            max_length=MAX_LEN,
            padding=True,
            return_tensors="pt",
        ).to(model.device)
        rows.append(model(**x).logits.float().softmax(1).cpu().numpy())
    return np.concatenate(rows)


if __name__ == "__main__":
    from src.data import load

    start = time.time()
    tokenizer, train, dev = load_tokenizer(), load("train"), load("dev")
    trainer = fine_tune(
        build_classifier(),
        tokenizer,
        Sentences(train.text, train.label, tokenizer),
        Sentences(dev.text, dev.label, tokenizer),
        OUTPUTS / NAME,
    )
    save(trainer, tokenizer, NAME)
    print(f"{(time.time() - start) / 60:.0f} minutes")
