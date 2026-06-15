# import torch
# from federated.client_train import train_local_model

# def run_federated_round():
#     # 1. Define the list of hospitals (Nodes)
#     hospitals = ['A', 'B', 'C', 'D', 'E']
    
#     # 2. Dictionary to store the learned weights from each hospital
#     all_hospital_updates = {}

#     print("🚀 Starting Federated Learning Round 1...\n")

#     # 3. Loop through each hospital and perform local training
#     for hospital_id in hospitals:
#         print(f"🏥 Training Node: Hospital {hospital_id}")
        
#         # Call the training function we wrote earlier
#         # It returns the "Smart Weights" (Gradients)
#         local_weights = train_local_model(hospital_id=hospital_id, epochs=5)
        
#         # Store the updates (In the next step, we will encrypt these!)
#         all_hospital_updates[hospital_id] = local_weights
        
#         print(f"✅ Hospital {hospital_id} has finished training.\n")

#     print("✨ All 5 hospitals have completed their local training!")
#     print(f"Total updates collected: {len(all_hospital_updates)}")
    
#     return all_hospital_updates

# if __name__ == "__main__":
#     # Start the process
#     collected_weights = run_federated_round()
    
#     # Tip: Print the shape of weights from Hospital A to verify
#     first_layer_weights = collected_weights['A']['fc1.weight']
#     print(f"\nVerification: Hospital A Layer 1 Weights Shape: {first_layer_weights.shape}")



import hashlib
import json
import math
import os
import random
import csv
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
try:
    import pandas as pd
except Exception:
    pd = None
import torch

from federated.client_train import train_local_model
from models.cardio_nn import get_model


BASE_DIR = os.path.abspath(os.path.dirname(__file__))
CLIENTS = ['A', 'B', 'C', 'D', 'E']
MINERS = [f"miner_{i}" for i in range(1, 8)]


# CRT moduli for packing k values into one integer.
CRT_MODULI = [1_000_000_007, 1_000_000_009, 1_000_000_033, 1_000_000_087]
K = len(CRT_MODULI)
MOD_PRODUCT = math.prod(CRT_MODULI)

# Quantized gradients live in Z_R.
R = 1_000_000_007
SCALE = 10_000.0


DH_P = 2_147_483_647
DH_G = 5


VSS_PRIME = 2_305_843_009_213_693_951


@dataclass
class Miner:
    miner_id: str
    stake: float


def _client_path(client_id: str) -> str:
    return os.path.join(BASE_DIR, 'data', 'processed', 'clients', f'hospital_{client_id}.csv')


def ensure_data_ready() -> None:
    clean_path = os.path.join(BASE_DIR, 'data', 'processed', 'clean_cardio.csv')
    client_paths = [_client_path(cid) for cid in CLIENTS]

    if not os.path.exists(clean_path):
        from preprocessing.clean_data import clean_cardio_data

        clean_cardio_data()

    if not all(os.path.exists(p) for p in client_paths):
        from preprocessing.partition_clients import partition_data

        partition_data(num_clients=len(CLIENTS))


def init_global_model(input_dim: int) -> Dict[str, torch.Tensor]:
    model = get_model(input_dim=input_dim)
    return {k: v.detach().clone() for k, v in model.state_dict().items()}


def flatten_state(state_dict: Dict[str, torch.Tensor]) -> Tuple[np.ndarray, List[str], List[Tuple[int, ...]], List[int]]:
    names: List[str] = []
    shapes: List[Tuple[int, ...]] = []
    sizes: List[int] = []
    flat_parts: List[np.ndarray] = []

    for name, tensor in state_dict.items():
        arr = tensor.detach().cpu().numpy().astype(np.float64)
        names.append(name)
        shapes.append(arr.shape)
        sizes.append(arr.size)
        flat_parts.append(arr.reshape(-1))

    return np.concatenate(flat_parts), names, shapes, sizes


def unflatten_state(flat_vec: np.ndarray, names: List[str], shapes: List[Tuple[int, ...]], sizes: List[int]) -> Dict[str, torch.Tensor]:
    state: Dict[str, torch.Tensor] = {}
    cursor = 0
    for name, shape, size in zip(names, shapes, sizes):
        segment = flat_vec[cursor: cursor + size]
        state[name] = torch.tensor(segment.reshape(shape), dtype=torch.float32)
        cursor += size
    return state


def quantize_to_ring(vec: np.ndarray) -> np.ndarray:
    scaled = np.round(vec * SCALE).astype(np.int64)
    return np.mod(scaled, R).astype(np.int64)


def ring_to_signed(vec: np.ndarray) -> np.ndarray:
    half = R // 2
    return np.where(vec > half, vec - R, vec).astype(np.int64)


def dequantize_from_ring(vec: np.ndarray) -> np.ndarray:
    return ring_to_signed(vec).astype(np.float64) / SCALE


def modinv(a: int, m: int) -> int:
    return pow(a, -1, m)


def crt_solve(residues: List[int], moduli: List[int]) -> int:
    total = 0
    big_m = math.prod(moduli)
    for ai, mi in zip(residues, moduli):
        Mi = big_m // mi
        inv = modinv(Mi % mi, mi)
        total = (total + ai * Mi * inv) % big_m
    return total


def crt_pack(vec: np.ndarray, moduli: List[int]) -> Tuple[List[int], int]:
    k = len(moduli)
    padded_len = math.ceil(len(vec) / k) * k
    if padded_len > len(vec):
        vec = np.concatenate([vec, np.zeros(padded_len - len(vec), dtype=np.int64)])

    packed: List[int] = []
    for idx in range(0, padded_len, k):
        residues = [int(vec[idx + j] % moduli[j]) for j in range(k)]
        packed.append(crt_solve(residues, moduli))
    return packed, padded_len


def crt_unpack(packed: List[int], moduli: List[int], original_len: int) -> np.ndarray:
    out: List[int] = []
    for y in packed:
        for mj in moduli:
            out.append(int(y % mj))
    return np.array(out[:original_len], dtype=np.int64)


def deterministic_prg_mask(shared_key: int, length: int) -> np.ndarray:
    seed_bytes = hashlib.sha256(str(shared_key).encode('utf-8')).digest()[:8]
    seed = int.from_bytes(seed_bytes, byteorder='big', signed=False)
    rng = np.random.default_rng(seed)
    return rng.integers(0, R, size=length, dtype=np.int64)


def dh_shared_secret(sk_i: int, pk_j: int) -> int:
    return pow(pk_j, sk_i, DH_P)


def apply_pairwise_mask(
    client_id: str,
    ordered_clients: List[str],
    private_keys: Dict[str, int],
    public_keys: Dict[str, int],
    grad_q: np.ndarray,
) -> np.ndarray:
    masked = grad_q.copy()
    i_pos = ordered_clients.index(client_id)
    for j_pos, other in enumerate(ordered_clients):
        if other == client_id:
            continue
        shared = dh_shared_secret(private_keys[client_id], public_keys[other])
        prg = deterministic_prg_mask(shared, len(grad_q))
        if i_pos < j_pos:
            masked = (masked + prg) % R
        else:
            masked = (masked - prg) % R
    return masked


def random_poly(secret: int, degree: int, prime: int, rng: random.Random) -> List[int]:
    coeffs = [secret]
    for _ in range(degree):
        coeffs.append(rng.randrange(0, prime))
    return coeffs


def eval_poly(coeffs: List[int], x: int, prime: int) -> int:
    acc = 0
    x_pow = 1
    for c in coeffs:
        acc = (acc + c * x_pow) % prime
        x_pow = (x_pow * x) % prime
    return acc


def share_secret_vss(secret: int, n: int, threshold: int, prime: int, rng: random.Random) -> List[Tuple[int, int]]:
    coeffs = random_poly(secret, threshold - 1, prime, rng)
    return [(x, eval_poly(coeffs, x, prime)) for x in range(1, n + 1)]


def reconstruct_secret(shares: List[Tuple[int, int]], prime: int) -> int:
    secret = 0
    for i, (xi, yi) in enumerate(shares):
        num = 1
        den = 1
        for j, (xj, _yj) in enumerate(shares):
            if i == j:
                continue
            num = (num * (-xj)) % prime
            den = (den * (xi - xj)) % prime
        lagrange = num * modinv(den % prime, prime)
        secret = (prime + secret + yi * lagrange) % prime
    return secret


def hash_commitment(vec: np.ndarray) -> str:
    h = hashlib.sha256()
    h.update(vec.tobytes())
    return h.hexdigest()


def elect_committee(miners: List[Miner], committee_size: int, rng: random.Random) -> List[str]:
    ids = [m.miner_id for m in miners]
    stakes = [m.stake for m in miners]
    chosen: List[str] = []
    pool_ids = ids.copy()
    pool_stakes = stakes.copy()
    while len(chosen) < committee_size and pool_ids:
        idx = rng.choices(range(len(pool_ids)), weights=pool_stakes, k=1)[0]
        chosen.append(pool_ids.pop(idx))
        pool_stakes.pop(idx)
    return chosen


def elect_leader(committee: List[str], miner_map: Dict[str, Miner], rng: random.Random) -> str:
    weights = [miner_map[mid].stake for mid in committee]
    return rng.choices(committee, weights=weights, k=1)[0]


def _load_feature_label_arrays(csv_path: str, target_col: str = 'cardio') -> Tuple[np.ndarray, np.ndarray]:
    if pd is not None:
        df = pd.read_csv(csv_path)
        drop_cols = [target_col] + (['id'] if 'id' in df.columns else [])
        feature_df = df.drop(columns=drop_cols)
        x = feature_df.values.astype(np.float32)
        y = df[target_col].values.astype(np.float32).reshape(-1, 1)
        return x, y

    with open(csv_path, 'r', newline='', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames or []
        if target_col not in fieldnames:
            raise ValueError(f"Target column '{target_col}' not found in {csv_path}")

        feature_cols = [c for c in fieldnames if c not in (target_col, 'id')]
        x_rows: List[List[float]] = []
        y_rows: List[float] = []

        for row in reader:
            x_rows.append([float(row[col]) for col in feature_cols])
            y_rows.append(float(row[target_col]))

    x = np.asarray(x_rows, dtype=np.float32)
    y = np.asarray(y_rows, dtype=np.float32).reshape(-1, 1)
    return x, y


def evaluate_global(global_state: Dict[str, torch.Tensor]) -> Dict[str, float]:
    clean_path = os.path.join(BASE_DIR, 'data', 'processed', 'clean_cardio.csv')
    x, y = _load_feature_label_arrays(clean_path, target_col='cardio')

    split_idx = int(0.8 * len(x))
    test_x = torch.tensor(x[split_idx:])
    test_y = torch.tensor(y[split_idx:])

    model = get_model(input_dim=test_x.shape[1])
    model.load_state_dict(global_state)
    model.eval()

    with torch.no_grad():
        probs = model(test_x)
        preds = (probs >= 0.5).float()
        acc = float((preds == test_y).float().mean().item())
        diff = probs - test_y
        mae = float(torch.mean(torch.abs(diff)).item())
        mse = float(torch.mean(diff ** 2).item())
        rmse = float(torch.sqrt(torch.mean(diff ** 2)).item())

        # Compute confusion and derived metrics
        y_true = test_y.numpy().reshape(-1)
        y_pred = preds.numpy().reshape(-1)
        tp = int(((y_pred == 1) & (y_true == 1)).sum())
        tn = int(((y_pred == 0) & (y_true == 0)).sum())
        fp = int(((y_pred == 1) & (y_true == 0)).sum())
        fn = int(((y_pred == 0) & (y_true == 1)).sum())

        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0

    return {
        'test_accuracy': acc,
        'test_size': int(len(test_x)),
        'mae': mae,
        'mse': mse,
        'rmse': rmse,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'tp': tp,
        'tn': tn,
        'fp': fp,
        'fn': fn,
    }


def run_pbfl(
    rounds: int = 5,
    local_epochs: int = 1,
    dropout_rate: float = 0.2,
    threshold: int = 3,
    committee_size: int = 5,
    random_seed: int = 42,
) -> Dict[str, object]:
    ensure_data_ready()

    rng = random.Random(random_seed)
    np.random.seed(random_seed)

    sample_x, _ = _load_feature_label_arrays(_client_path(CLIENTS[0]), target_col='cardio')
    input_dim = int(sample_x.shape[1])
    global_state = init_global_model(input_dim)

    miners = [Miner(mid, stake=rng.uniform(10.0, 100.0)) for mid in MINERS]
    miner_map = {m.miner_id: m for m in miners}
    reserve_committee = elect_committee(miners, committee_size=committee_size, rng=rng)
    print(f"Reserve committee elected: {reserve_committee}")

    # Initialization: each client publishes keypair and shares sk_i to reserve committee via VSS.
    private_keys = {cid: rng.randrange(2, DH_P - 2) for cid in CLIENTS}
    public_keys = {cid: pow(DH_G, private_keys[cid], DH_P) for cid in CLIENTS}

    key_shares: Dict[str, Dict[str, Tuple[int, int]]] = {cid: {} for cid in CLIENTS}
    for cid in CLIENTS:
        shares = share_secret_vss(private_keys[cid], n=len(reserve_committee), threshold=threshold, prime=VSS_PRIME, rng=rng)
        for m_idx, miner_id in enumerate(reserve_committee):
            key_shares[cid][miner_id] = shares[m_idx]

    history: List[Dict[str, object]] = []
    chain: List[Dict[str, object]] = []

    for round_id in range(1, rounds + 1):
        print(f"\n===== Round {round_id} =====")
        committee = elect_committee(miners, committee_size=committee_size, rng=rng)
        leader = elect_leader(committee, miner_map, rng=rng)

        dropped = sorted([cid for cid in CLIENTS if rng.random() < dropout_rate])
        if len(dropped) >= len(CLIENTS):
            dropped = dropped[:-1]
        active = [cid for cid in CLIENTS if cid not in dropped]

        print(f"Leader: {leader}")
        print(f"Active clients: {active}")
        print(f"Dropped clients: {dropped}")

        global_flat, names, shapes, sizes = flatten_state(global_state)
        vec_len = len(global_flat)

        local_packed: Dict[str, List[int]] = {}
        commitments: Dict[str, str] = {}
        train_losses: Dict[str, float] = {}

        for cid in active:
            local_result = train_local_model(
                hospital_id=cid,
                epochs=local_epochs,
                global_state_dict=global_state,
                base_dir=BASE_DIR,
                return_metadata=True,
            )
            local_flat, _, _, _ = flatten_state(local_result['weights'])
            delta = local_flat - global_flat
            delta_q = quantize_to_ring(delta)

            masked_q = apply_pairwise_mask(
                client_id=cid,
                ordered_clients=CLIENTS,
                private_keys=private_keys,
                public_keys=public_keys,
                grad_q=delta_q,
            )

            packed, _ = crt_pack(masked_q, CRT_MODULI)
            local_packed[cid] = packed
            commitments[cid] = hash_commitment(delta_q)
            train_losses[cid] = float(local_result['train_loss'])

        packed_len = len(next(iter(local_packed.values()))) if local_packed else 0
        aggregated_packed = [0] * packed_len
        for packed in local_packed.values():
            for i, y in enumerate(packed):
                aggregated_packed[i] = (aggregated_packed[i] + y) % MOD_PRODUCT

        masked_sum_q = crt_unpack(aggregated_packed, CRT_MODULI, vec_len) if aggregated_packed else np.zeros(vec_len, dtype=np.int64)

        if dropped:
            minus_term = np.zeros(vec_len, dtype=np.int64)
            plus_term = np.zeros(vec_len, dtype=np.int64)

            for dropped_cid in dropped:
                available_miners = reserve_committee[:threshold]
                shares = [key_shares[dropped_cid][mid] for mid in available_miners]
                recovered_sk = reconstruct_secret(shares, VSS_PRIME)
                recovered_sk = int(recovered_sk % (DH_P - 1))
                if recovered_sk <= 1:
                    recovered_sk += 2

                i_pos = CLIENTS.index(dropped_cid)
                for active_cid in active:
                    m_pos = CLIENTS.index(active_cid)
                    shared = dh_shared_secret(recovered_sk, public_keys[active_cid])
                    prg = deterministic_prg_mask(shared, vec_len)
                    if i_pos > m_pos:
                        minus_term = (minus_term + prg) % R
                    else:
                        plus_term = (plus_term + prg) % R

            global_delta_q = (masked_sum_q - minus_term + plus_term) % R
        else:
            global_delta_q = masked_sum_q

        delta_float_sum = dequantize_from_ring(global_delta_q)
        avg_delta = delta_float_sum / max(1, len(active))

        updated_flat = global_flat + avg_delta
        global_state = unflatten_state(updated_flat, names, shapes, sizes)

        # Simple stake update incentive.
        for m in miners:
            if m.miner_id == leader:
                m.stake += 0.5
            else:
                m.stake = max(1.0, m.stake - 0.05)

        eval_metrics = evaluate_global(global_state)
        round_record = {
            'round': round_id,
            'leader': leader,
            'active_clients': active,
            'dropped_clients': dropped,
            'avg_train_loss': float(np.mean(list(train_losses.values()))) if train_losses else None,
            'test_accuracy': eval_metrics['test_accuracy'],
            'mae': eval_metrics['mae'],
            'mse': eval_metrics['mse'],
            'rmse': eval_metrics['rmse'],
            'precision': eval_metrics.get('precision'),
            'recall': eval_metrics.get('recall'),
            'f1': eval_metrics.get('f1'),
            'tp': eval_metrics.get('tp'),
            'tn': eval_metrics.get('tn'),
            'fp': eval_metrics.get('fp'),
            'fn': eval_metrics.get('fn'),
            'test_size': eval_metrics['test_size'],
        }
        history.append(round_record)

        block = {
            'round': round_id,
            'seed_next': int(rng.randrange(1, 10**9)),
            'leader_proof_vrf_sim': hashlib.sha256(f"{leader}-{round_id}-{random_seed}".encode('utf-8')).hexdigest(),
            'global_gradient_commitment': hash_commitment(global_delta_q),
            'local_gradient_commitments': commitments,
            'leader': leader,
            'committee': committee,
        }
        chain.append(block)

        print(
            f"Round {round_id} result: "
            f"avg_loss={round_record['avg_train_loss']:.4f} "
            f"test_acc={round_record['test_accuracy']:.4f} "
            f"mae={round_record['mae']:.6f} "
            f"mse={round_record['mse']:.6f} "
            f"rmse={round_record['rmse']:.6f} "
            f"| Precision={round_record.get('precision', 0.0):.4f} "
            f"Recall={round_record.get('recall', 0.0):.4f} "
            f"F1={round_record.get('f1', 0.0):.4f} "
            f"(TN={round_record.get('tn',0)} FP={round_record.get('fp',0)} FN={round_record.get('fn',0)} TP={round_record.get('tp',0)})"
        )

    final_metrics = evaluate_global(global_state)
    output = {
        'config': {
            'rounds': rounds,
            'local_epochs': local_epochs,
            'dropout_rate': dropout_rate,
            'threshold': threshold,
            'committee_size': committee_size,
            'clients': CLIENTS,
            'miners': MINERS,
            'crt_moduli': CRT_MODULI,
            'ring_modulus': R,
            'scale': SCALE,
            'seed': random_seed,
        },
        'history': history,
        'final_metrics': final_metrics,
        'reserve_committee': reserve_committee,
        'chain': chain,
    }

    out_dir = os.path.join(BASE_DIR, 'data', 'processed')
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, 'pbfl_results.json')
    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump(output, f, indent=2)

    print("\nTraining complete. Results saved to data/processed/pbfl_results.json")
    print(f"Final test accuracy: {final_metrics['test_accuracy']:.4f}")
    print("\nTest Metrics")
    print(f"MAE:  {final_metrics['mae']:.6f}")
    print(f"MSE:  {final_metrics['mse']:.6f}")
    print(f"RMSE: {final_metrics['rmse']:.6f}")
    print(f"Precision: {final_metrics.get('precision', 0.0):.4f} | Recall: {final_metrics.get('recall', 0.0):.4f} | F1: {final_metrics.get('f1',0.0):.4f}")
    print(f"Aggregated confusion: TN={final_metrics.get('tn',0)} FP={final_metrics.get('fp',0)} FN={final_metrics.get('fn',0)} TP={final_metrics.get('tp',0)}")
    return output


if __name__ == "__main__":
    run_pbfl(rounds=5, local_epochs=1, dropout_rate=0.2, threshold=3, committee_size=5, random_seed=42)