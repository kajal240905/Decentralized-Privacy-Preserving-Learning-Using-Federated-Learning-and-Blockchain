import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import csv
import sys
import os
from typing import Dict, Any
import numpy as np


sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from models.cardio_nn import get_model


class HospitalDataset(Dataset):
    def __init__(self, csv_file):
        with open(csv_file, 'r', newline='', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            fieldnames = reader.fieldnames or []
            if 'cardio' not in fieldnames:
                raise ValueError(f"Missing required 'cardio' label column in {csv_file}")

            feature_cols = [c for c in fieldnames if c not in ('cardio', 'id')]
            x_rows = []
            y_rows = []
            for row in reader:
                x_rows.append([float(row[col]) for col in feature_cols])
                y_rows.append(float(row['cardio']))

        self.X = np.asarray(x_rows, dtype=np.float32)
        self.y = np.asarray(y_rows, dtype=np.float32).reshape(-1, 1)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return torch.tensor(self.X[idx]), torch.tensor(self.y[idx])

def _resolve_client_path(hospital_id: str, base_dir: str | None = None) -> str:
    if base_dir is None:
        base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
    return os.path.join(base_dir, 'data', 'processed', 'clients', f'hospital_{hospital_id}.csv')


def train_local_model(
    hospital_id='A',
    epochs=5,
    lr=0.01,
    batch_size=32,
    global_state_dict: Dict[str, torch.Tensor] | None = None,
    base_dir: str | None = None,
    return_metadata: bool = False,
):
    # Path to the specific hospital's data
    data_path = _resolve_client_path(hospital_id, base_dir)

    # Load data using PyTorch primitives
    dataset = HospitalDataset(data_path)
    train_loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    # Initialize the model blueprint
    input_dim = dataset.X.shape[1]
    model = get_model(input_dim=input_dim)
    if global_state_dict is not None:
        model.load_state_dict(global_state_dict)
    model.train()

    # Loss and Optimizer
    criterion = nn.BCELoss()  # Binary Cross Entropy for 0/1 classification
    optimizer = optim.Adam(model.parameters(), lr=lr)

    print(f"--- Starting Training for Hospital {hospital_id} ---")
    avg_loss = 0.0
    for epoch in range(epochs):
        running_loss = 0.0
        for inputs, labels in train_loader:
            optimizer.zero_grad()  # Reset gradients
            outputs = model(inputs)  # Forward pass
            loss = criterion(outputs, labels)
            loss.backward()  # Backward pass (calculate gradients)
            optimizer.step()  # Update weights
            running_loss += loss.item()

        avg_loss = running_loss / max(1, len(train_loader))
        print(f"Epoch {epoch+1}/{epochs} | Loss: {avg_loss:.4f}")

    # 4. Extract Local Updates (Gradients/Weights)
    # In PBFL, we will encrypt these values next
    local_weights = {name: param.data.clone() for name, param in model.named_parameters()}

    print(f"Training Complete for Hospital {hospital_id}.\n")

    if return_metadata:
        return {
            'weights': local_weights,
            'train_loss': avg_loss,
            'num_samples': len(dataset),
            'input_dim': input_dim,
        }

    return local_weights

if __name__ == "__main__":
    # Test training with Hospital A
    updated_weights = train_local_model(hospital_id='A')