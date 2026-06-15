from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, confusion_matrix, precision_score, recall_score


ROOT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_DATA_PATH = ROOT_DIR.parent / 'varationMajorDoubleMask' / 'data.csv'

_INITIALIZED = False
_FEATURE_COLUMNS: list[str] = []
_TARGET_COLUMN = 'cardio'
_HOSPITAL_IDS = ['A', 'B', 'C', 'D', 'E']
_HOSPITAL_SPLITS: dict[str, tuple[np.ndarray, np.ndarray]] = {}


class CardioMLP(nn.Module):
    def __init__(self, input_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 32),
            nn.ReLU(),
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Linear(16, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def _initialize_dataset() -> None:
    global _INITIALIZED, _FEATURE_COLUMNS, _HOSPITAL_SPLITS
    if _INITIALIZED:
        return

    df = pd.read_csv(DEFAULT_DATA_PATH)
    if _TARGET_COLUMN not in df.columns:
        raise ValueError(f"Target column '{_TARGET_COLUMN}' not found in {DEFAULT_DATA_PATH}")

    numeric_df = df.select_dtypes(include=[np.number]).copy()
    _FEATURE_COLUMNS = [c for c in numeric_df.columns if c != _TARGET_COLUMN]

    features = numeric_df[_FEATURE_COLUMNS].to_numpy(dtype=np.float32)
    target = numeric_df[_TARGET_COLUMN].to_numpy(dtype=np.float32)

    indices = np.arange(len(features))
    splits = np.array_split(indices, len(_HOSPITAL_IDS))
    _HOSPITAL_SPLITS = {}
    for hospital_id, split in zip(_HOSPITAL_IDS, splits, strict=False):
        train_idx, val_idx = np.array_split(split, [int(0.8 * len(split))])
        if len(val_idx) == 0 and len(train_idx) > 1:
            train_idx, val_idx = train_idx[:-1], train_idx[-1:]
        _HOSPITAL_SPLITS[hospital_id] = (train_idx, val_idx)

    _INITIALIZED = True


def _build_model() -> CardioMLP:
    _initialize_dataset()
    return CardioMLP(input_dim=len(_FEATURE_COLUMNS))


def _evaluate(model: nn.Module, x_val: np.ndarray, y_val: np.ndarray, threshold: float) -> tuple[float, dict]:
    model.eval()
    with torch.no_grad():
        logits = model(torch.from_numpy(x_val)).cpu().numpy()
        probs = 1.0 / (1.0 + np.exp(-logits))
        preds = (probs >= threshold).astype(np.int32)

    y_true = y_val.astype(np.int32)
    acc = accuracy_score(y_true, preds)
    rec = recall_score(y_true, preds, zero_division=0)
    prec = precision_score(y_true, preds, zero_division=0)
    tn, fp, fn, tp = confusion_matrix(y_true, preds, labels=[0, 1]).ravel()
    return acc, {
        'tn': int(tn),
        'fp': int(fp),
        'fn': int(fn),
        'tp': int(tp),
        'recall': float(rec),
        'precision': float(prec),
    }


def train_local_model(
    hospital_id: str,
    epochs: int = 5,
    pos_weight_value: float | None = 4.0,
    pred_threshold: float = 0.35,
    min_recall_for_threshold: float = 0.90,
    min_accuracy_for_threshold: float = 0.80,
):
    _initialize_dataset()
    if hospital_id not in _HOSPITAL_SPLITS:
        raise ValueError(f"Unknown hospital_id '{hospital_id}'")

    train_idx, val_idx = _HOSPITAL_SPLITS[hospital_id]
    df = pd.read_csv(DEFAULT_DATA_PATH).select_dtypes(include=[np.number]).copy()
    x = df[_FEATURE_COLUMNS].to_numpy(dtype=np.float32)
    y = df[_TARGET_COLUMN].to_numpy(dtype=np.float32)

    x_train, y_train = x[train_idx], y[train_idx]
    x_val, y_val = x[val_idx], y[val_idx]

    model = _build_model()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    if pos_weight_value is None:
        positives = max(float(y_train.sum()), 1.0)
        negatives = max(float(len(y_train) - y_train.sum()), 1.0)
        pos_weight_value = negatives / positives
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([float(pos_weight_value)]))

    x_train_tensor = torch.from_numpy(x_train)
    y_train_tensor = torch.from_numpy(y_train)

    model.train()
    for _ in range(epochs):
        optimizer.zero_grad()
        logits = model(x_train_tensor)
        loss = loss_fn(logits, y_train_tensor)
        loss.backward()
        optimizer.step()

    acc, confusion = _evaluate(model, x_val, y_val, pred_threshold)
    if confusion['recall'] < min_recall_for_threshold or acc < min_accuracy_for_threshold:
        pass

    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}, float(acc), confusion