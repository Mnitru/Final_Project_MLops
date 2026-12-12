"""Bidirectional LSTM text classifier (PyTorch rewrite of Main_DL.py).

Differences with the original script, on purpose:
- the vocabulary is built on the training split only (the original fitted it on all the data);
- early stopping and the learning-rate schedule use a validation split taken from the training
  split (the original used the test set, which leaks test information into model selection);
- smaller network, so that a run takes minutes on a CPU.
"""

from __future__ import annotations

import copy
import os
import time
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch
from sklearn.model_selection import train_test_split
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
from torch.utils.data import DataLoader, TensorDataset

PAD, OOV = 0, 1


class Vocab:
    """Word <-> index mapping. 0 is padding, 1 is any unknown word."""

    def __init__(self, words: Sequence[str]) -> None:
        self.itos = ["<pad>", "<unk>", *words]
        self.stoi = {w: i for i, w in enumerate(self.itos)}

    @classmethod
    def build(cls, texts: Sequence[str], size: int) -> Vocab:
        counts = Counter(w for t in texts for w in t.split())
        # Sort by frequency, then alphabetically, so that ties are broken deterministically.
        words = sorted(counts, key=lambda w: (-counts[w], w))[: max(size - 2, 0)]
        return cls(words)

    def __len__(self) -> int:
        return len(self.itos)

    def encode(self, text: str, max_len: int) -> list[int]:
        ids = [self.stoi.get(w, OOV) for w in text.split()][:max_len]
        return ids or [OOV]  # an empty text still has length 1

    def to_dict(self) -> dict[str, Any]:
        return {"itos": self.itos}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Vocab:
        return cls(data["itos"][2:])


def encode_texts(
    vocab: Vocab, texts: Sequence[str], max_len: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Post-padded index matrix [n, max_len] and the true length of each row."""
    ids = np.zeros((len(texts), max_len), dtype=np.int64)
    lengths = np.zeros(len(texts), dtype=np.int64)
    for i, text in enumerate(texts):
        row = vocab.encode(text, max_len)
        ids[i, : len(row)] = row
        lengths[i] = len(row)
    return torch.from_numpy(ids), torch.from_numpy(lengths)


class SpatialDropout(nn.Module):
    """Drop whole embedding dimensions for a sequence (Keras SpatialDropout1D)."""

    def __init__(self, p: float) -> None:
        super().__init__()
        self.p = p

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # x: [batch, seq, emb]
        if not self.training or self.p == 0:
            return x
        mask = x.new_empty(x.size(0), 1, x.size(2)).bernoulli_(1 - self.p) / (1 - self.p)
        return x * mask


class LSTMClassifier(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        n_classes: int,
        embedding_dim: int,
        hidden_size: int,
        bidirectional: bool,
        spatial_dropout: float,
        dropout: float,
        dense_size: int,
        pooling: str = "max",
    ) -> None:
        super().__init__()
        if pooling not in {"max", "last"}:
            raise ValueError(f"Unknown pooling '{pooling}' (expected max or last)")
        self.pooling = pooling
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=PAD)
        self.spatial_dropout = SpatialDropout(spatial_dropout)
        self.lstm = nn.LSTM(
            embedding_dim, hidden_size, batch_first=True, bidirectional=bidirectional
        )
        out_size = hidden_size * (2 if bidirectional else 1)
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(out_size, dense_size),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(dense_size, n_classes),
        )

    def forward(self, x: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        emb = self.spatial_dropout(self.embedding(x))
        packed = pack_padded_sequence(emb, lengths.cpu(), batch_first=True, enforce_sorted=False)
        out_packed, (h_n, _) = self.lstm(packed)
        if self.pooling == "max":
            # Max over every time step (padding excluded): long articles keep information
            # from their beginning, which the last hidden state tends to forget.
            out, out_len = pad_packed_sequence(out_packed, batch_first=True)
            steps = torch.arange(out.size(1), device=out.device)[None, :]
            mask = steps < out_len.to(out.device)[:, None]
            h = out.masked_fill(~mask.unsqueeze(-1), float("-inf")).max(dim=1).values
        else:
            h = torch.cat([h_n[-2], h_n[-1]], dim=1) if self.lstm.bidirectional else h_n[-1]
        return self.head(h)


def pick_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


@torch.no_grad()
def predict_logits(model, ids, lengths, device, batch_size: int = 128) -> torch.Tensor:
    model.eval()
    out = []
    for start in range(0, len(ids), batch_size):
        xb = ids[start : start + batch_size].to(device)
        lb = lengths[start : start + batch_size]
        out.append(model(xb, lb).float().cpu())
    return torch.cat(out)


@dataclass
class LSTMResult:
    model: LSTMClassifier
    vocab: Vocab
    test_pred: list[str]
    history: list[dict[str, float]] = field(default_factory=list)
    best_epoch: int = 0
    train_seconds: float = 0.0
    device: str = "cpu"


def build_model(vocab_size: int, n_classes: int, cfg) -> LSTMClassifier:
    return LSTMClassifier(
        vocab_size=vocab_size,
        n_classes=n_classes,
        embedding_dim=int(cfg.embedding_dim),
        hidden_size=int(cfg.hidden_size),
        bidirectional=bool(cfg.bidirectional),
        spatial_dropout=float(cfg.spatial_dropout),
        dropout=float(cfg.dropout),
        dense_size=int(cfg.dense_size),
        pooling=str(cfg.get("pooling", "max")),
    )


def train_lstm(
    train_texts: Sequence[str],
    train_labels: Sequence[str],
    test_texts: Sequence[str],
    classes: Sequence[str],
    cfg,
    seed: int,
    on_epoch: Callable[[dict[str, float]], None] | None = None,
) -> LSTMResult:
    """Train with early stopping on a validation split; return best model and test predictions."""
    device = pick_device(cfg.device)
    if device.type == "cpu":
        torch.set_num_threads(int(cfg.num_threads))
    else:
        # Deterministic cuBLAS / cuDNN kernels: same seed, same GPU -> same model
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)

    classes = list(classes)
    label_ids = {c: i for i, c in enumerate(classes)}
    y = np.array([label_ids[label] for label in train_labels])
    idx_train, idx_val = train_test_split(
        np.arange(len(y)), test_size=float(cfg.val_size), random_state=seed, stratify=y
    )
    texts = list(train_texts)
    vocab = Vocab.build([texts[i] for i in idx_train], int(cfg.vocab_size))
    ids, lengths = encode_texts(vocab, texts, int(cfg.max_len))
    y_t = torch.from_numpy(y)

    loader = DataLoader(
        TensorDataset(ids[idx_train], lengths[idx_train], y_t[idx_train]),
        batch_size=int(cfg.batch_size),
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
    )
    val_ids, val_len, val_y = ids[idx_val], lengths[idx_val], y_t[idx_val]

    model = build_model(len(vocab), len(classes), cfg).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=float(cfg.learning_rate))
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=float(cfg.lr_factor), patience=int(cfg.lr_patience)
    )
    loss_fn = nn.CrossEntropyLoss()

    best_acc, best_loss, best_epoch, best_state, wait = -1.0, float("inf"), 0, None, 0
    history: list[dict[str, float]] = []
    start = time.perf_counter()
    for epoch in range(1, int(cfg.epochs) + 1):
        model.train()
        seen, correct, loss_sum = 0, 0, 0.0
        for xb, lb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            logits = model(xb, lb)
            loss = loss_fn(logits, yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            seen += len(yb)
            loss_sum += loss.item() * len(yb)
            correct += (logits.argmax(1) == yb).sum().item()

        val_logits = predict_logits(model, val_ids, val_len, device)
        val_loss = loss_fn(val_logits, val_y).item()
        val_acc = (val_logits.argmax(1) == val_y).float().mean().item()
        scheduler.step(val_loss)
        row = {
            "epoch": epoch,
            "train_loss": loss_sum / seen,
            "train_acc": correct / seen,
            "val_loss": val_loss,
            "val_acc": val_acc,
            "lr": optimizer.param_groups[0]["lr"],
        }
        history.append(row)
        if on_epoch:
            on_epoch(row)

        if val_acc > best_acc or (val_acc == best_acc and val_loss < best_loss):
            best_acc, best_loss, best_epoch, wait = val_acc, val_loss, epoch, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            wait += 1
            if wait >= int(cfg.patience):
                break

    model.load_state_dict(best_state)
    test_ids, test_len = encode_texts(vocab, list(test_texts), int(cfg.max_len))
    pred = predict_logits(model, test_ids, test_len, device).argmax(1).tolist()
    return LSTMResult(
        model=model,
        vocab=vocab,
        test_pred=[classes[i] for i in pred],
        history=history,
        best_epoch=best_epoch,
        train_seconds=time.perf_counter() - start,
        device=str(device),
    )
