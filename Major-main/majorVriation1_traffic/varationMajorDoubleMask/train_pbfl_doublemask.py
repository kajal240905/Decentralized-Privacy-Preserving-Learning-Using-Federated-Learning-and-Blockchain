import argparse
import copy
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import mean_absolute_error, mean_squared_error


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


class GRURegressor(nn.Module):
    def __init__(self, input_size: int, hidden_size: int, num_layers: int = 1):
        super().__init__()
        self.gru = nn.GRU(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
        )
        self.head = nn.Linear(hidden_size, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.gru(x)
        return self.head(out[:, -1, :]).squeeze(-1)


@dataclass
class ClientData:
    x: np.ndarray
    y: np.ndarray


def make_sequences(
    features: np.ndarray,
    targets: np.ndarray,
    seq_len: int,
) -> tuple[np.ndarray, np.ndarray]:
    x_seq = []
    y_seq = []
    for i in range(len(features) - seq_len):
        x_seq.append(features[i : i + seq_len])
        y_seq.append(targets[i + seq_len])
    return np.asarray(x_seq, dtype=np.float32), np.asarray(y_seq, dtype=np.float32)


def split_clients(x: np.ndarray, y: np.ndarray, num_clients: int) -> list[ClientData]:
    idx = np.arange(len(x))
    splits = np.array_split(idx, num_clients)
    clients = []
    for split in splits:
        clients.append(ClientData(x=x[split], y=y[split]))
    return clients


def get_batches(x: np.ndarray, y: np.ndarray, batch_size: int, shuffle: bool = True):
    idx = np.arange(len(x))
    if shuffle:
        np.random.shuffle(idx)
    for start in range(0, len(idx), batch_size):
        b = idx[start : start + batch_size]
        yield torch.from_numpy(x[b]), torch.from_numpy(y[b])


def evaluate_rmse(model: nn.Module, x: np.ndarray, y: np.ndarray, device: torch.device) -> float:
    model.eval()
    with torch.no_grad():
        preds = model(torch.from_numpy(x).to(device)).cpu().numpy()
    return math.sqrt(mean_squared_error(y, preds))


def local_train(
    global_model: nn.Module,
    client: ClientData,
    epochs: int,
    batch_size: int,
    lr: float,
    device: torch.device,
) -> tuple[dict[str, torch.Tensor], int]:
    local_model = copy.deepcopy(global_model).to(device)
    local_model.train()

    optim = torch.optim.Adam(local_model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()

    for _ in range(epochs):
        for bx, by in get_batches(client.x, client.y, batch_size=batch_size, shuffle=True):
            bx, by = bx.to(device), by.to(device)
            optim.zero_grad()
            pred = local_model(bx)
            loss = loss_fn(pred, by)
            loss.backward()
            optim.step()

    return {k: v.detach().cpu().clone() for k, v in local_model.state_dict().items()}, len(client.x)


def add_ldp_noise_to_update(
    local_state: dict[str, torch.Tensor],
    global_state: dict[str, torch.Tensor],
    epsilon: float,
    sensitivity: float,
) -> dict[str, torch.Tensor]:
    if epsilon <= 0:
        return local_state

    sigma = sensitivity / epsilon
    noisy = {}
    for key in local_state:
        delta = local_state[key] - global_state[key]
        if delta.is_floating_point():
            noise = torch.normal(mean=0.0, std=sigma, size=delta.shape)
            noisy[key] = global_state[key] + delta + noise
        else:
            noisy[key] = local_state[key].clone()
    return noisy


def zero_like_state(reference_state: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    return {key: torch.zeros_like(value) for key, value in reference_state.items()}


def add_state_dicts(
    left: dict[str, torch.Tensor],
    right: dict[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    return {key: left[key] + right[key] for key in left}


def subtract_state_dicts(
    left: dict[str, torch.Tensor],
    right: dict[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    return {key: left[key] - right[key] for key in left}


def generate_mask_state(
    reference_state: dict[str, torch.Tensor],
    seed: int,
    std: float,
) -> dict[str, torch.Tensor]:
    if std <= 0:
        return zero_like_state(reference_state)

    generator = torch.Generator().manual_seed(seed)
    masks: dict[str, torch.Tensor] = {}
    for key, value in reference_state.items():
        if value.is_floating_point():
            masks[key] = torch.normal(
                mean=0.0,
                std=std,
                size=value.shape,
                generator=generator,
            )
        else:
            masks[key] = torch.zeros_like(value)
    return masks


def fedavg(states_and_sizes: list[tuple[dict[str, torch.Tensor], int]]) -> dict[str, torch.Tensor]:
    total = sum(size for _, size in states_and_sizes)
    out = {}
    for key in states_and_sizes[0][0].keys():
        acc = None
        for state, size in states_and_sizes:
            contrib = state[key] * (size / total)
            acc = contrib if acc is None else acc + contrib
        out[key] = acc
    return out


def validate_client_state(
    model_template: nn.Module,
    state: dict[str, torch.Tensor],
    x_val: np.ndarray,
    y_val: np.ndarray,
    device: torch.device,
    threshold_rmse: float,
) -> bool:
    temp = copy.deepcopy(model_template).to(device)
    temp.load_state_dict(state)
    rmse = evaluate_rmse(temp, x_val, y_val, device)
    return rmse <= threshold_rmse


def parse_args() -> argparse.Namespace:
    base_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="PBFL with double masking for CSV time-series-like data")
    parser.add_argument("--data", type=str, default=str(base_dir / "data.csv"))
    parser.add_argument("--target", type=str, default="pulse_pressure")
    parser.add_argument("--max-rows", type=int, default=0)
    parser.add_argument("--seq-len", type=int, default=12)
    parser.add_argument("--clients", type=int, default=8)
    parser.add_argument("--rounds", type=int, default=10)
    parser.add_argument("--local-epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--hidden-size", type=int, default=32)
    parser.add_argument("--num-layers", type=int, default=1)
    parser.add_argument("--threshold-rmse", type=float, default=2.0)
    parser.add_argument("--epsilon", type=float, default=0.0)
    parser.add_argument("--sensitivity", type=float, default=1.0)
    parser.add_argument("--client-mask-std", type=float, default=0.05)
    parser.add_argument("--server-mask-std", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save-model", type=str, default=str(base_dir / "models" / "pbfl_doublemask_gru.pt"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    df = pd.read_csv(args.data)
    if args.max_rows > 0:
        df = df.iloc[: args.max_rows].copy()
    if args.target not in df.columns:
        raise ValueError(f"Target column '{args.target}' not found. Available: {list(df.columns)}")

    numeric_df = df.select_dtypes(include=[np.number]).copy()
    if args.target not in numeric_df.columns:
        raise ValueError("Target must be numeric for GRU regression.")

    feature_cols = [c for c in numeric_df.columns if c != args.target]
    x_raw = numeric_df[feature_cols].to_numpy(dtype=np.float32)
    y_raw = numeric_df[args.target].to_numpy(dtype=np.float32)

    x_seq, y_seq = make_sequences(x_raw, y_raw, seq_len=args.seq_len)

    n = len(x_seq)
    n_train = int(0.7 * n)
    n_val = int(0.15 * n)

    x_train, y_train = x_seq[:n_train], y_seq[:n_train]
    x_val, y_val = x_seq[n_train : n_train + n_val], y_seq[n_train : n_train + n_val]
    x_test, y_test = x_seq[n_train + n_val :], y_seq[n_train + n_val :]

    clients = split_clients(x_train, y_train, num_clients=args.clients)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = GRURegressor(
        input_size=x_train.shape[-1],
        hidden_size=args.hidden_size,
        num_layers=args.num_layers,
    ).to(device)

    for rnd in range(1, args.rounds + 1):
        global_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        accepted_updates: list[tuple[dict[str, torch.Tensor], dict[str, torch.Tensor], int]] = []

        for client_index, client in enumerate(clients):
            local_state, local_size = local_train(
                model,
                client,
                epochs=args.local_epochs,
                batch_size=args.batch_size,
                lr=args.lr,
                device=device,
            )

            local_state = add_ldp_noise_to_update(
                local_state,
                global_state,
                epsilon=args.epsilon,
                sensitivity=args.sensitivity,
            )

            if not validate_client_state(
                model,
                local_state,
                x_val,
                y_val,
                device,
                threshold_rmse=args.threshold_rmse,
            ):
                continue

            mask_seed = args.seed + rnd * 10_000 + client_index * 2
            client_mask = generate_mask_state(local_state, seed=mask_seed, std=args.client_mask_std)
            server_mask = generate_mask_state(local_state, seed=mask_seed + 1, std=args.server_mask_std)
            double_mask = add_state_dicts(client_mask, server_mask)
            masked_update = add_state_dicts(local_state, double_mask)

            accepted_updates.append((masked_update, double_mask, local_size))

        if not accepted_updates:
            print(f"Round {rnd}: no client update accepted (threshold={args.threshold_rmse}).")
            continue

        masked_avg = fedavg([(state, size) for state, _, size in accepted_updates])
        mask_avg = fedavg([(mask, size) for _, mask, size in accepted_updates])
        new_state = subtract_state_dicts(masked_avg, mask_avg)
        model.load_state_dict(new_state)

        val_rmse = evaluate_rmse(model, x_val, y_val, device)
        print(f"Round {rnd}: accepted={len(accepted_updates)}/{len(clients)}, val_rmse={val_rmse:.4f}")

    model.eval()
    with torch.no_grad():
        y_pred = model(torch.from_numpy(x_test).to(device)).cpu().numpy()

    mae = mean_absolute_error(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    rmse = math.sqrt(mse)

    save_path = Path(args.save_model)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), save_path)

    print("\nTest Metrics")
    print(f"MAE:  {mae:.6f}")
    print(f"MSE:  {mse:.6f}")
    print(f"RMSE: {rmse:.6f}")
    print(f"Saved model to: {save_path}")


if __name__ == "__main__":
    main()