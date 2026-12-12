"""Fine-tuning of a pretrained transformer (DistilBERT by default) with Hugging Face.

Replaces the ktrain BERT of the reference table. It works on the original article text (the
transformer has its own tokenizer), with the same train/test split as the other models.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from bbc.lstm import pick_device


@dataclass
class BertResult:
    model: Any
    tokenizer: Any
    test_pred: list[str]
    history: list[dict[str, float]] = field(default_factory=list)
    train_seconds: float = 0.0
    device: str = "cpu"
    model_revision: str = "unknown"


def _encode(tokenizer, texts: Sequence[str], max_len: int):
    enc = tokenizer(
        list(texts), truncation=True, max_length=max_len, padding="max_length", return_tensors="pt"
    )
    return enc["input_ids"], enc["attention_mask"]


def train_bert(
    train_texts: Sequence[str],
    train_labels: Sequence[str],
    test_texts: Sequence[str],
    classes: Sequence[str],
    cfg,
    seed: int,
    on_epoch: Callable[[dict[str, float]], None] | None = None,
) -> BertResult:
    from transformers import (
        AutoModelForSequenceClassification,
        AutoTokenizer,
        get_linear_schedule_with_warmup,
    )

    torch.manual_seed(seed)
    np.random.seed(seed)
    device = pick_device(cfg.device)
    use_amp = bool(cfg.fp16) and device.type == "cuda"
    classes = list(classes)
    label_ids = {c: i for i, c in enumerate(classes)}

    tokenizer = AutoTokenizer.from_pretrained(cfg.pretrained)
    model = AutoModelForSequenceClassification.from_pretrained(
        cfg.pretrained,
        num_labels=len(classes),
        id2label=dict(enumerate(classes)),
        label2id=label_ids,
    ).to(device)
    revision = getattr(model.config, "_commit_hash", None) or "unknown"

    ids, mask = _encode(tokenizer, train_texts, int(cfg.max_len))
    y = torch.tensor([label_ids[label] for label in train_labels])
    loader = DataLoader(
        TensorDataset(ids, mask, y),
        batch_size=int(cfg.batch_size),
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
    )
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=float(cfg.learning_rate), weight_decay=float(cfg.weight_decay)
    )
    total_steps = int(cfg.epochs) * len(loader)
    scheduler = get_linear_schedule_with_warmup(
        optimizer, int(float(cfg.warmup_ratio) * total_steps), total_steps
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    history: list[dict[str, float]] = []
    start = time.perf_counter()
    for epoch in range(1, int(cfg.epochs) + 1):
        model.train()
        seen, correct, loss_sum = 0, 0, 0.0
        for xb, mb, yb in loader:
            xb, mb, yb = xb.to(device), mb.to(device), yb.to(device)
            optimizer.zero_grad()
            with torch.autocast(device_type=device.type, enabled=use_amp):
                out = model(input_ids=xb, attention_mask=mb, labels=yb)
            scaler.scale(out.loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            seen += len(yb)
            loss_sum += out.loss.item() * len(yb)
            correct += (out.logits.argmax(1) == yb).sum().item()
        row = {"epoch": epoch, "train_loss": loss_sum / seen, "train_acc": correct / seen}
        history.append(row)
        if on_epoch:
            on_epoch(row)

    model.eval()
    test_ids, test_mask = _encode(tokenizer, test_texts, int(cfg.max_len))
    preds: list[int] = []
    with torch.no_grad():
        for s in range(0, len(test_ids), 64):
            with torch.autocast(device_type=device.type, enabled=use_amp):
                logits = model(
                    input_ids=test_ids[s : s + 64].to(device),
                    attention_mask=test_mask[s : s + 64].to(device),
                ).logits
            preds.extend(logits.argmax(1).tolist())
    return BertResult(
        model=model,
        tokenizer=tokenizer,
        test_pred=[classes[i] for i in preds],
        history=history,
        train_seconds=time.perf_counter() - start,
        device=str(device),
        model_revision=revision,
    )
