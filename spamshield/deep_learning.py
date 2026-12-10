"""Small, reproducible CPU TextCNN research baseline (no model downloads)."""
from __future__ import annotations

import json
import os
import re
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score, precision_score, recall_score, matthews_corrcoef
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from .training import DATA, MODELS, REPORTS, _load_splits, write_reports

TOKEN_RE = re.compile(r"(?u)\b\w+\b|[^\w\s]")
MAX_VOCAB = 40_000
MAX_LENGTH = 160
EMBEDDING_DIM = 64


def tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall(str(text).lower())


class TextCNN(nn.Module):
    def __init__(self, vocab_size: int, class_count: int):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, EMBEDDING_DIM, padding_idx=0)
        self.convs = nn.ModuleList([nn.Conv1d(EMBEDDING_DIM, 64, k, padding=k // 2) for k in (3, 4, 5)])
        self.dropout = nn.Dropout(0.35)
        self.output = nn.Linear(64 * len(self.convs), class_count)

    def forward(self, ids):
        embedded = self.embedding(ids).transpose(1, 2)
        pooled = [torch.relu(conv(embedded)).amax(dim=2) for conv in self.convs]
        return self.output(self.dropout(torch.cat(pooled, dim=1)))


class TextCNNRuntime:
    """Load and run only a locally generated state_dict with weights-only deserialization."""
    def __init__(self, model_path: Path | None = None, vocabulary_path: Path | None = None):
        root = Path(__file__).resolve().parents[1]
        self.model_path = model_path or root / "models" / "desktop" / "sms_textcnn_state.pt"
        self.vocabulary_path = vocabulary_path or root / "models" / "metadata" / "sms_textcnn_vocab.json"
        if not self.model_path.exists() or not self.vocabulary_path.exists():
            raise FileNotFoundError("TextCNN model or vocabulary artifact is missing")
        metadata = json.loads(self.vocabulary_path.read_text(encoding="utf-8"))
        self.vocabulary = metadata["vocabulary"]
        self.classes = metadata["classes"]
        weights = torch.load(self.model_path, map_location="cpu", weights_only=True)
        self.model = TextCNN(int(weights["vocab_size"]), int(weights["class_count"]))
        self.model.load_state_dict(weights["state_dict"])
        self.model.eval()

    def classify(self, text: str) -> dict:
        started = time.perf_counter()
        ids = _encode([text], self.vocabulary)
        with torch.inference_mode():
            probs = torch.softmax(self.model(ids)[0], dim=0).tolist()
        best = max(range(len(probs)), key=probs.__getitem__)
        return {"label": self.classes[best], "confidence": float(probs[best]),
                "probabilities": dict(zip(self.classes, map(float, probs))),
                "latency_ms": (time.perf_counter() - started) * 1000,
                "model_version": "0.1.0-textcnn"}


class TextCNNRuntime:
    """Load and run only a locally generated state_dict with weights-only deserialization."""
    def __init__(self, model_path: Path | None = None, vocabulary_path: Path | None = None):
        root = Path(__file__).resolve().parents[1]
        self.model_path = model_path or root / "models" / "desktop" / "sms_textcnn_state.pt"
        self.vocabulary_path = vocabulary_path or root / "models" / "metadata" / "sms_textcnn_vocab.json"
        if not self.model_path.exists() or not self.vocabulary_path.exists():
            raise FileNotFoundError("TextCNN model or vocabulary artifact is missing")
        metadata = json.loads(self.vocabulary_path.read_text(encoding="utf-8"))
        self.vocabulary = metadata["vocabulary"]
        self.classes = metadata["classes"]
        weights = torch.load(self.model_path, map_location="cpu", weights_only=True)
        self.model = TextCNN(int(weights["vocab_size"]), int(weights["class_count"]))
        self.model.load_state_dict(weights["state_dict"])
        self.model.eval()

    def classify(self, text: str) -> dict:
        started = time.perf_counter()
        ids = _encode([text], self.vocabulary)
        with torch.inference_mode():
            probs = torch.softmax(self.model(ids)[0], dim=0).tolist()
        best = max(range(len(probs)), key=probs.__getitem__)
        return {"label": self.classes[best], "confidence": float(probs[best]),
                "probabilities": dict(zip(self.classes, map(float, probs))),
                "latency_ms": (time.perf_counter() - started) * 1000,
                "model_version": "0.1.0-textcnn"}


def _encode(texts: list[str], vocabulary: dict[str, int]) -> torch.Tensor:
    result = np.zeros((len(texts), MAX_LENGTH), dtype=np.int64)
    unknown = vocabulary["<unk>"]
    for row, text in enumerate(texts):
        ids = [vocabulary.get(token, unknown) for token in tokenize(text)[:MAX_LENGTH]]
        if ids:
            result[row, :len(ids)] = ids
    return torch.from_numpy(result)


def _evaluate(model, x, y, classes, device) -> dict:
    model.eval()
    predictions = []
    with torch.inference_mode():
        for start in range(0, len(x), 512):
            logits = model(x[start:start + 512].to(device))
            predictions.extend(logits.argmax(1).cpu().tolist())
    p = np.asarray(predictions)
    return {"accuracy": float(accuracy_score(y, p)),
            "precision_macro": float(precision_score(y, p, average="macro", zero_division=0)),
            "recall_macro": float(recall_score(y, p, average="macro", zero_division=0)),
            "macro_f1": float(f1_score(y, p, average="macro", zero_division=0)),
            "weighted_f1": float(f1_score(y, p, average="weighted", zero_division=0)),
            "balanced_accuracy": float(balanced_accuracy_score(y, p)),
            "mcc": float(matthews_corrcoef(y, p)),
            "labels": classes, "confusion_matrix": confusion_matrix(y, p, labels=list(range(len(classes)))).tolist()}


def train_textcnn(epochs: int = 5, profile: str = "low-memory") -> dict:
    splits = _load_splits("sms")
    if splits is None:
        raise RuntimeError("SMS group-aware splits are unavailable")
    train, val, test = splits
    if profile == "low-memory" and len(train) > 50_000:
        train = train.sample(n=50_000, random_state=42)
    classes = sorted(train.label.astype(str).unique().tolist())
    class_to_id = {c: i for i, c in enumerate(classes)}
    train_text = train.text.fillna("").astype(str).tolist()
    val_text = val.text.fillna("").astype(str).tolist()
    test_text = test.text.fillna("").astype(str).tolist()
    # Vocabulary is learned from training text only.
    counter = Counter(token for text in train_text for token in tokenize(text))
    tokens = [word for word, _ in counter.most_common(MAX_VOCAB - 2)]
    vocab = {"<pad>": 0, "<unk>": 1, **{word: i + 2 for i, word in enumerate(tokens)}}
    x_train = _encode(train_text, vocab)
    x_val = _encode(val_text, vocab)
    x_test = _encode(test_text, vocab)
    y_train = torch.tensor([class_to_id[x] for x in train.label.astype(str)], dtype=torch.long)
    y_val = np.asarray([class_to_id.get(x, -1) for x in val.label.astype(str)])
    y_test = np.asarray([class_to_id.get(x, -1) for x in test.label.astype(str)])
    valid_val = y_val >= 0; valid_test = y_test >= 0
    y_val = y_val[valid_val]; x_val = x_val[torch.from_numpy(valid_val)]
    y_test = y_test[valid_test]; x_test = x_test[torch.from_numpy(valid_test)]
    y_val_t = torch.tensor(y_val, dtype=torch.long)
    torch.manual_seed(42); np.random.seed(42)
    torch.set_num_threads(max(1, min(6, os.cpu_count() or 1)))
    device = torch.device("cpu")
    model = TextCNN(len(vocab), len(classes)).to(device)
    counts = np.bincount(y_train.numpy(), minlength=len(classes)).astype(np.float32)
    class_weights = torch.tensor(np.sqrt(counts.sum() / np.maximum(counts, 1)), dtype=torch.float32)
    class_weights = class_weights / class_weights.mean()
    loss_fn = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    loader = DataLoader(TensorDataset(x_train, y_train), batch_size=256, shuffle=True, num_workers=0)
    best_f1 = -1.0; best_state = None; stale = 0; history = []
    started = time.perf_counter()
    for epoch in range(1, max(1, epochs) + 1):
        model.train(); running = 0.0
        for bx, by in loader:
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(bx), by)
            loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0); optimizer.step()
            running += float(loss.detach())
        val_metrics = _evaluate(model, x_val, y_val, classes, device)
        history.append({"epoch": epoch, "train_loss": running / max(1, len(loader)), "validation_macro_f1": val_metrics["macro_f1"]})
        if val_metrics["macro_f1"] > best_f1:
            best_f1 = val_metrics["macro_f1"]; stale = 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            stale += 1
        if stale >= 2:
            break
    if best_state is not None:
        model.load_state_dict(best_state)
    validation = _evaluate(model, x_val, y_val, classes, device)
    test = _evaluate(model, x_test, y_test, classes, device)
    sample = x_test[:min(200, len(x_test))]
    model.eval()
    with torch.inference_mode():
        for _ in range(2): model(sample[:8])
        t0 = time.perf_counter()
        for i in range(len(sample)): model(sample[i:i + 1])
        test["mean_inference_ms_per_message"] = (time.perf_counter() - t0) * 1000 / max(1, len(sample))
    MODELS.mkdir(parents=True, exist_ok=True)
    REPORTS.joinpath("evaluation").mkdir(parents=True, exist_ok=True)
    model_path = MODELS / "sms_textcnn_state.pt"
    torch.save({"state_dict": model.state_dict(), "vocab_size": len(vocab), "class_count": len(classes)}, model_path)
    vocab_path = Path(__file__).resolve().parents[1] / "models" / "metadata" / "sms_textcnn_vocab.json"
    vocab_path.parent.mkdir(parents=True, exist_ok=True)
    vocab_path.write_text(json.dumps({"vocabulary": vocab, "classes": classes, "max_length": MAX_LENGTH}, ensure_ascii=False), encoding="utf-8")
    card = {"model_version": "0.1.0", "dataset": "sms", "architecture": "TextCNN (embedding + Conv1D kernels 3/4/5)",
            "device": str(device), "epochs_completed": len(history), "best_validation_macro_f1": best_f1,
            "validation": validation, "test": test, "training_records": len(train),
            "validation_records": len(val), "test_records": int(valid_test.sum()), "observed_labels": classes,
            "vocabulary_size": len(vocab), "max_sequence_length": MAX_LENGTH, "training_seconds": time.perf_counter() - started,
            "artifact": str(model_path.relative_to(Path(__file__).resolve().parents[1])), "artifact_bytes": model_path.stat().st_size,
            "vocabulary_artifact": str(vocab_path.relative_to(Path(__file__).resolve().parents[1])),
            "checkpoint_format": "PyTorch state_dict; load with weights_only=True", "deployed": False,
            "training_curve": history,
            "provenance": sorted(set(train.source_dataset.astype(str)))}
    card_path = REPORTS / "evaluation" / "sms_textcnn_model_card.json"
    card_path.write_text(json.dumps(card, indent=2, ensure_ascii=False), encoding="utf-8")
    result = {"dataset": "sms", "model": "TextCNN", "status": "trained-experimental", "selected": False,
              "validation": validation, "test": test, "training_seconds": card["training_seconds"],
              "artifact_bytes": model_path.stat().st_size, "validation_curve": history}
    metrics_path = REPORTS / "model_metrics.json"
    metrics = json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.exists() else []
    metrics = [r for r in metrics if r.get("model") != "TextCNN"] + [result]
    write_reports(metrics)
    return card
