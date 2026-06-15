import csv
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset, TensorDataset

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from models.cardio_nn import get_model


BASE_DIR = Path(__file__).resolve().parent.parent
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _stratified_split_indices(y_flat, val_ratio=0.2, seed=42):
    rng = np.random.default_rng(seed)
    y_flat = y_flat.astype(int)

    pos_idx = np.where(y_flat == 1)[0]
    neg_idx = np.where(y_flat == 0)[0]

    rng.shuffle(pos_idx)
    rng.shuffle(neg_idx)

    pos_val_count = max(1, int(len(pos_idx) * val_ratio)) if len(pos_idx) > 1 else 0
    neg_val_count = max(1, int(len(neg_idx) * val_ratio)) if len(neg_idx) > 1 else 0

    val_idx = np.concatenate([pos_idx[:pos_val_count], neg_idx[:neg_val_count]])
    train_idx = np.concatenate([pos_idx[pos_val_count:], neg_idx[neg_val_count:]])

    if len(train_idx) == 0:
        train_idx = val_idx
    if len(val_idx) == 0:
        val_idx = train_idx

    rng.shuffle(train_idx)
    rng.shuffle(val_idx)
    return train_idx, val_idx


def _metrics_from_probs(probs, labels, threshold):
    preds = (probs > threshold).astype(np.float32)
    labels = labels.astype(np.float32)

    tp = int(((preds == 1) & (labels == 1)).sum())
    tn = int(((preds == 0) & (labels == 0)).sum())
    fp = int(((preds == 1) & (labels == 0)).sum())
    fn = int(((preds == 0) & (labels == 1)).sum())

    total = len(labels)
    acc = (tp + tn) / total if total else 0.0
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    specificity = tn / (tn + fp) if (tn + fp) else 0.0
    balanced_acc = (recall + specificity) / 2
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0

    return {
        'acc': acc,
        'precision': precision,
        'recall': recall,
        'specificity': specificity,
        'balanced_acc': balanced_acc,
        'f1': f1,
        'tp': tp,
        'tn': tn,
        'fp': fp,
        'fn': fn,
    }


def _select_threshold(probs, labels, default_threshold=0.5, min_recall=0.90, min_accuracy=0.80):
    best_medical = None
    best_recall_then_acc = None
    best_accuracy = None
    best_f1 = None

    for t in np.arange(0.10, 0.71, 0.01):
        metrics = _metrics_from_probs(probs, labels, float(t))
        candidate = (float(t), metrics)

        if metrics['recall'] >= min_recall and metrics['acc'] >= min_accuracy:
            current_score = 0.65 * metrics['acc'] + 0.25 * metrics['f1'] + 0.10 * metrics['recall']
            if best_medical is None:
                best_medical = candidate
            else:
                best_score = (
                    0.65 * best_medical[1]['acc']
                    + 0.25 * best_medical[1]['f1']
                    + 0.10 * best_medical[1]['recall']
                )
                if current_score > best_score:
                    best_medical = candidate

        if metrics['recall'] >= min_recall:
            if (
                best_recall_then_acc is None
                or metrics['acc'] > best_recall_then_acc[1]['acc']
                or (
                    metrics['acc'] == best_recall_then_acc[1]['acc']
                    and metrics['specificity'] > best_recall_then_acc[1]['specificity']
                )
            ):
                best_recall_then_acc = candidate

        if (
            best_accuracy is None
            or metrics['acc'] > best_accuracy[1]['acc']
            or (metrics['acc'] == best_accuracy[1]['acc'] and metrics['f1'] > best_accuracy[1]['f1'])
        ):
            best_accuracy = candidate

        if best_f1 is None or metrics['f1'] > best_f1[1]['f1']:
            best_f1 = candidate

    if best_medical is not None:
        return best_medical
    if best_recall_then_acc is not None:
        return best_recall_then_acc
    if best_accuracy is not None:
        return best_accuracy

    fallback_metrics = _metrics_from_probs(probs, labels, default_threshold)
    return best_f1 if best_f1 is not None else (default_threshold, fallback_metrics)


def _load_numeric_csv(csv_file, target_col='cardio'):
    with open(csv_file, 'r', newline='', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        fieldnames = list(reader.fieldnames or [])

        if target_col not in fieldnames:
            raise ValueError("Target column 'cardio' missing")

        feature_cols = [c for c in fieldnames if c != target_col]
        x_rows = []
        y_rows = []

        for row in reader:
            x_rows.append([float(row[c]) for c in feature_cols])
            y_rows.append(float(row[target_col]))

    x = np.asarray(x_rows, dtype=np.float32)
    y = np.asarray(y_rows, dtype=np.float32).reshape(-1, 1)
    return x, y


class HospitalDataset(Dataset):
    def __init__(self, csv_file):
        self.X, self.y = _load_numeric_csv(csv_file)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return torch.tensor(self.X[idx]), torch.tensor(self.y[idx])


def train_local_model(
    hospital_id='A',
    epochs=20,
    lr=0.0008,
    batch_size=32,
    pos_weight_value=None,
    pred_threshold=0.50,
    min_recall_for_threshold=0.70,
    min_accuracy_for_threshold=0.70,
):
    data_path = BASE_DIR / 'data' / 'processed' / 'clients' / f'hospital_{hospital_id}.csv'

    if not data_path.exists():
        raise FileNotFoundError(f"Missing file: {data_path}")

    dataset = HospitalDataset(data_path)
    y_np = dataset.y.reshape(-1)
    train_idx, val_idx = _stratified_split_indices(y_np, val_ratio=0.2, seed=42)

    x_train = torch.tensor(dataset.X[train_idx], dtype=torch.float32)
    y_train = torch.tensor(dataset.y[train_idx], dtype=torch.float32)
    x_val = torch.tensor(dataset.X[val_idx], dtype=torch.float32)
    y_val = torch.tensor(dataset.y[val_idx], dtype=torch.float32)

    # Normalize using train statistics to improve optimizer stability.
    train_mean = x_train.mean(dim=0, keepdim=True)
    train_std = x_train.std(dim=0, keepdim=True)
    train_std = torch.where(train_std < 1e-6, torch.ones_like(train_std), train_std)
    x_train = (x_train - train_mean) / train_std
    x_val = (x_val - train_mean) / train_std

    train_loader = DataLoader(TensorDataset(x_train, y_train), batch_size=batch_size, shuffle=True, drop_last=True)
    val_loader = DataLoader(TensorDataset(x_val, y_val), batch_size=batch_size, shuffle=False)

    model = get_model(input_dim=dataset.X.shape[1]).to(DEVICE)
    model.train()

    if pos_weight_value is None:
        y_train_np = y_train.cpu().numpy().reshape(-1)
        pos_count = float((y_train_np == 1).sum())
        neg_count = float((y_train_np == 0).sum())
        pos_weight_value = (neg_count / pos_count) if pos_count > 0 else 1.0
        pos_weight_value = float(min(max(pos_weight_value, 0.8), 2.5))

    pos_weight = torch.tensor([pos_weight_value], dtype=torch.float32).to(DEVICE)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=2)

    print(f"\nTraining Hospital {hospital_id}")

    best_state = None
    best_val_acc = -1.0

    for epoch in range(epochs):
        correct = total = 0
        running_loss = 0

        for x, y in train_loader:
            x, y = x.to(DEVICE), y.to(DEVICE)

            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()

            probs = torch.sigmoid(logits)
            preds = (probs > pred_threshold).float()
            correct += (preds == y).sum().item()
            total += y.size(0)

        acc = correct / total if total else 0.0

        model.eval()
        val_correct = 0
        val_total = 0
        with torch.no_grad():
            for x_val_batch, y_val_batch in val_loader:
                x_val_batch, y_val_batch = x_val_batch.to(DEVICE), y_val_batch.to(DEVICE)
                val_probs = torch.sigmoid(model(x_val_batch))
                val_preds = (val_probs > pred_threshold).float()
                val_correct += (val_preds == y_val_batch).sum().item()
                val_total += y_val_batch.size(0)

        val_acc = (val_correct / val_total) if val_total else 0.0
        scheduler.step(val_acc)

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        print(
            f"Epoch {epoch + 1} | Loss: {running_loss / len(train_loader):.4f} "
            f"| TrainAcc: {acc:.4f} | ValAcc: {val_acc:.4f}"
        )
        model.train()

    if best_state is not None:
        model.load_state_dict(best_state)

    model.eval()
    all_val_probs = []
    all_val_labels = []

    with torch.no_grad():
        for x, y in val_loader:
            x = x.to(DEVICE)
            logits = model(x)
            probs = torch.sigmoid(logits).cpu().numpy().reshape(-1)
            all_val_probs.append(probs)
            all_val_labels.append(y.numpy().reshape(-1))

    val_probs = np.concatenate(all_val_probs)
    val_labels = np.concatenate(all_val_labels)

    tuned_threshold, _ = _select_threshold(
        val_probs,
        val_labels,
        default_threshold=pred_threshold,
        min_recall=min_recall_for_threshold,
        min_accuracy=min_accuracy_for_threshold,
    )

    full_loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    all_probs = []
    all_labels = []

    with torch.no_grad():
        for x, y in full_loader:
            x = (x - train_mean) / train_std
            x = x.to(DEVICE)
            logits = model(x)
            probs = torch.sigmoid(logits).cpu().numpy().reshape(-1)
            all_probs.append(probs)
            all_labels.append(y.numpy().reshape(-1))

    full_probs = np.concatenate(all_probs)
    full_labels = np.concatenate(all_labels)
    metrics = _metrics_from_probs(full_probs, full_labels, tuned_threshold)

    confusion = {
        'tp': int(metrics['tp']),
        'tn': int(metrics['tn']),
        'fp': int(metrics['fp']),
        'fn': int(metrics['fn']),
    }

    print(f"\nFinal Acc: {metrics['acc'] * 100:.2f}%")
    print(
        f"Precision: {metrics['precision']:.4f} | Recall/Sensitivity: {metrics['recall']:.4f} "
        f"| Specificity: {metrics['specificity']:.4f} | F1: {metrics['f1']:.4f} "
        f"| BalancedAcc: {metrics['balanced_acc']:.4f}"
    )
    print(f"Threshold: {tuned_threshold:.2f} | PosWeight: {pos_weight_value:.2f}")

    weights = {k: v.clone() for k, v in model.state_dict().items()}
    return weights, metrics['acc'], confusion


if __name__ == '__main__':
    train_local_model('A')
