import csv
import hashlib
import math
import os
import platform
import time
from pathlib import Path
from statistics import mean

import torch

from federated.client_train import train_local_model
from encryption.paillier_helper import generate_paillier_keys, encrypt_weights
from encryption.single_masking import (
    PRIME,
    aggregate_encrypted_updates,
    apply_single_mask,
    generate_client_seed,
    remove_single_mask,
    shamir_reconstruct,
    shamir_split,
)
from blockchain import PBFLBlockchain


def _safe_package_version(package_name):
    try:
        from importlib.metadata import version

        return version(package_name)
    except Exception:
        return "not-found"


def _get_ram_gb():
    if os.name == 'nt':
        try:
            import ctypes

            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ('dwLength', ctypes.c_ulong),
                    ('dwMemoryLoad', ctypes.c_ulong),
                    ('ullTotalPhys', ctypes.c_ulonglong),
                    ('ullAvailPhys', ctypes.c_ulonglong),
                    ('ullTotalPageFile', ctypes.c_ulonglong),
                    ('ullAvailPageFile', ctypes.c_ulonglong),
                    ('ullTotalVirtual', ctypes.c_ulonglong),
                    ('ullAvailVirtual', ctypes.c_ulonglong),
                    ('ullAvailExtendedVirtual', ctypes.c_ulonglong),
                ]

            stat = MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat))
            return stat.ullTotalPhys / float(1024**3)
        except Exception:
            return None

    return None


def _infer_dataset_metadata(base_dir):
    processed_dir = Path(base_dir) / 'data' / 'processed'
    candidates = [
        ('Cardiovascular Disease Dataset', processed_dir / 'clean_cardio.csv'),
        ('Stroke Prediction Dataset', processed_dir / 'clean_stroke.csv'),
        ('Diabetic Dataset', processed_dir / 'clean_diabetic.csv'),
    ]

    dataset_name = 'Unknown Dataset'
    dataset_path = None
    for name, path in candidates:
        if path.exists():
            dataset_name = name
            dataset_path = path
            break

    target_variable = 'Unknown'
    samples = 0
    features = 0
    missing_values = False
    class_balance = 'Unknown'

    if dataset_path is not None:
        with open(dataset_path, 'r', newline='', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            fieldnames = list(reader.fieldnames or [])

            if fieldnames:
                target_candidates = ['cardio', 'stroke', 'target', 'label', 'outcome']
                target_variable = next((c for c in target_candidates if c in fieldnames), fieldnames[-1])
                features = int(max(0, len(fieldnames) - (1 if target_variable in fieldnames else 0)))

            target_counts = {}
            missing_tokens = {'', 'na', 'n/a', 'nan', 'none', '?'}

            for row in reader:
                samples += 1

                for value in row.values():
                    if value is None or str(value).strip().lower() in missing_tokens:
                        missing_values = True
                        break

                if target_variable in row:
                    label = str(row[target_variable]).strip()
                    target_counts[label] = target_counts.get(label, 0) + 1

            if samples > 0 and len(target_counts) == 2:
                max_ratio = max(target_counts.values()) / float(samples)
                class_balance = 'Balanced' if max_ratio <= 0.6 else 'Imbalanced'
            elif samples > 0:
                class_balance = 'Imbalanced'

    return {
        'dataset_name': dataset_name,
        'dataset_path': str(dataset_path) if dataset_path is not None else 'not-found',
        'source': 'Kaggle/UCI/Hospital records',
        'samples': samples,
        'features': features,
        'target_variable': target_variable,
        'target_description': 'Binary classification (0 = No disease, 1 = Disease)',
        'class_balance': class_balance,
        'missing_values': missing_values,
    }


def _print_results_section_header(dataset_meta, env_meta, config_meta):
    print("\n" + "=" * 78)
    print("RESULTS SECTION")
    print("=" * 78)

    print("\n1) Dataset Information")
    print(f"Dataset Name: {dataset_meta['dataset_name']}")
    print(f"Source: {dataset_meta['source']}")
    print(f"Number of Samples (N): {dataset_meta['samples']}")
    print(f"Number of Features (d): {dataset_meta['features']}")
    print(f"Target Variable: {dataset_meta['target_variable']}")
    print(f"Task: {dataset_meta['target_description']}")
    print(f"Data Characteristics: {dataset_meta['class_balance']} | Missing values present: {dataset_meta['missing_values']}")

    print("\n2) Experimental Environment")
    print(f"Programming Language: Python {env_meta['python_version']}")
    print(
        "Frameworks/Libraries: "
        f"PyTorch {env_meta['torch_version']}, NumPy {env_meta['numpy_version']}, "
        f"Pandas {env_meta['pandas_version']}, phe {env_meta['phe_version']}"
    )
    print(
        f"Hardware: CPU={env_meta['cpu']} | RAM={env_meta['ram_gb']} GB | "
        f"GPU={env_meta['gpu']}"
    )

    print("\n3) Model Configurations")
    print("Neural Network Architecture: cardio_nn (see models/cardio_nn.py)")
    print("Loss Function: L = BCEWithLogitsLoss")
    print("Optimizer: Adam, theta = theta - eta * grad(L)")
    print(
        f"Learning Rate: {config_meta['learning_rate']} | Batch Size: {config_meta['batch_size']} "
        f"| Epochs: {config_meta['epochs']}"
    )

    print("\n4) Federated Learning Setup")
    print(
        f"Clients (Hospitals): {config_meta['client_count']} ({', '.join(config_meta['client_ids'])}) "
        f"| Communication Rounds: {config_meta['communication_rounds']}"
    )
    print(f"Client Selection Strategy: {config_meta['client_selection_mode']}")
    print(f"Dropout Simulation: {config_meta['dropout']}")

    print("\n5) Security Components Used")
    print(f"Paillier Homomorphic Encryption: {config_meta['paillier']}")
    print(f"Single Masking: {config_meta['single_masking']}")
    print(f"Shamir Secret Sharing: {config_meta['shamir']}")
    print(f"Blockchain Logging: {config_meta['blockchain']}")
    print("Secure aggregation is performed using Paillier encryption and masking techniques.")

    print("\n7) Compared Methods")
    print("- GRU-FL (Baseline)")
    print("- PBFL + Single Mask")
    print("- PBFL + Double Mask")
    print("- Full PBFL (Proposed)")
    print("- PBFL + Adaptive Selection")


def _metrics_from_confusion(confusion):
    tn = int(confusion.get('tn', 0))
    fp = int(confusion.get('fp', 0))
    fn = int(confusion.get('fn', 0))
    tp = int(confusion.get('tp', 0))
    total = tn + fp + fn + tp
    if total == 0:
        return 0.0, 0.0, 0.0

    # For binary hard labels, |y-yhat| and (y-yhat)^2 are 1 only on misclassification.
    error_rate = (fp + fn) / float(total)
    mae = error_rate
    mse = error_rate
    rmse = math.sqrt(mse)
    return mae, mse, rmse


def _count_model_parameters(weights):
    count = 0
    for value in weights.values():
        if hasattr(value, 'numel'):
            count += int(value.numel())
        elif isinstance(value, (list, tuple)):
            count += len(value)
    return count


def _print_results_footer(
    confusion_matrices,
    uploaded_hospitals,
    accuracies,
    timing,
    complexity_meta,
):
    print("\n6) Evaluation Metrics")
    print("MAE = (1/n) * sum(|y - yhat|)")
    print("MSE = (1/n) * sum((y - yhat)^2)")
    print("RMSE = sqrt(MSE)")
    print("\nPer-client metrics")
    print("Hospital | Accuracy | MAE | MSE | RMSE")

    all_mae = []
    all_mse = []
    all_rmse = []

    for h in uploaded_hospitals:
        mae, mse, rmse = _metrics_from_confusion(confusion_matrices[h])
        all_mae.append(mae)
        all_mse.append(mse)
        all_rmse.append(rmse)
        print(f"{h:>8} | {accuracies[h]*100:7.2f}% | {mae:0.6f} | {mse:0.6f} | {rmse:0.6f}")

    print(
        f"Average  | {mean(accuracies[h] for h in uploaded_hospitals)*100:7.2f}% | "
        f"{mean(all_mae):0.6f} | {mean(all_mse):0.6f} | {mean(all_rmse):0.6f}"
    )

    # Additional per-client classification metrics: Precision, Recall, F1 and confusion breakdown
    print("\nPer-client classification metrics")
    print("Hospital | Accuracy | Precision | Recall | F1 | TN FP FN TP")

    precisions = []
    recalls = []
    f1s = []
    total_tn = total_fp = total_fn = total_tp = 0

    for h in uploaded_hospitals:
        cm = confusion_matrices.get(h, {})
        tn = int(cm.get('tn', 0))
        fp = int(cm.get('fp', 0))
        fn = int(cm.get('fn', 0))
        tp = int(cm.get('tp', 0))

        total = tn + fp + fn + tp
        acc = accuracies.get(h, 0.0)
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0

        precisions.append(precision)
        recalls.append(recall)
        f1s.append(f1)

        total_tn += tn
        total_fp += fp
        total_fn += fn
        total_tp += tp

        print(
            f"{h:>8} | {acc*100:7.2f}% | {precision:0.4f} | {recall:0.4f} | {f1:0.4f} | "
            f"{tn} {fp} {fn} {tp}"
        )

    # Overall aggregated metrics across uploaded hospitals
    overall_total = total_tn + total_fp + total_fn + total_tp
    overall_acc = (total_tn + total_tp) / overall_total if overall_total else 0.0
    overall_precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) else 0.0
    overall_recall = total_tp / (total_tp + total_fn) if (total_tp + total_fn) else 0.0
    overall_f1 = (2 * overall_precision * overall_recall / (overall_precision + overall_recall)) if (overall_precision + overall_recall) else 0.0

    print("\nOverall aggregated classification metrics")
    print(
        f"Accuracy: {overall_acc*100:0.2f}% | Precision: {overall_precision:0.4f} | "
        f"Recall: {overall_recall:0.4f} | F1: {overall_f1:0.4f}"
    )
    print(f"Aggregated confusion: TN={total_tn} FP={total_fp} FN={total_fn} TP={total_tp}")

    print("\n8) Runtime Execution Details")
    print(f"Time per training round: {timing['round_total_sec']:.4f} sec")
    print(f"Total local training time: {timing['total_train_sec']:.4f} sec")
    print(f"Total encryption+masking time: {timing['total_encrypt_sec']:.4f} sec")
    print(f"Aggregation time: {timing['aggregation_sec']:.4f} sec")
    print("Runtime includes local training, encryption, secure aggregation, and optional blockchain logging.")

    print("\n9) Computational Complexity")
    print("Local Training: O(E * N * d)")
    print("Encryption (Paillier): O(P)")
    print("Aggregation: O(K * P)")
    print("Masking: O(P)")
    print("Overall: O(E * N * d + K * P)")
    print(
        "Where: "
        f"E={complexity_meta['epochs']}, N={complexity_meta['samples']}, d={complexity_meta['features']}, "
        f"K={complexity_meta['clients']}, P={complexity_meta['parameters']}"
    )

    print("\n10) Output Results to Show")
    print("- MAE/MSE/RMSE table printed above")
    print("- Graph support available via graph.py")
    print("- Confusion matrix per client printed in final accuracy section")
    print("- Accuracy per client printed")
    print("=" * 78 + "\n")


def _summarize_encrypted_update(encrypted_update):
    summary = {}
    for layer_name, layer_value in encrypted_update.items():
        encrypted_values = layer_value.get('encrypted', [])
        summary[layer_name] = {
            'encrypted_count': len(encrypted_values),
            'sampled': bool(layer_value.get('sampled', False)),
            'original_length': int(layer_value.get('original_length', len(encrypted_values))),
        }
    return summary


def _deterministic_uniform(tag, low=0.0, high=1.0):
    digest = hashlib.sha256(tag.encode("utf-8")).digest()
    raw = int.from_bytes(digest[:8], "big") / float(2**64)
    return low + (high - low) * raw


def _build_client_profiles(hospitals):
    profiles = {}
    for h in hospitals:
        profiles[h] = {
            'quality_prior': _deterministic_uniform(f"quality:{h}", 0.55, 0.9),
            'latency_ms': _deterministic_uniform(f"latency:{h}", 80.0, 260.0),
            'reliability': _deterministic_uniform(f"reliability:{h}", 0.7, 0.98),
            'trust': _deterministic_uniform(f"trust:{h}", 0.5, 0.9),
        }
    return profiles


def _compute_selection_scores(hospitals, profiles, previous_acc, selection_weights):
    quality_w = selection_weights.get('quality', 0.45)
    trust_w = selection_weights.get('trust', 0.30)
    reliability_w = selection_weights.get('reliability', 0.20)
    latency_w = selection_weights.get('latency', 0.20)

    latencies = [profiles[h]['latency_ms'] for h in hospitals]
    min_lat = min(latencies)
    max_lat = max(latencies)
    den = (max_lat - min_lat) if (max_lat - min_lat) > 0 else 1.0

    scores = {}
    for h in hospitals:
        quality_signal = previous_acc.get(h, profiles[h]['quality_prior'])
        latency_norm = (profiles[h]['latency_ms'] - min_lat) / den

        score = (
            (quality_w * quality_signal)
            + (trust_w * profiles[h]['trust'])
            + (reliability_w * profiles[h]['reliability'])
            - (latency_w * latency_norm)
        )
        scores[h] = float(score)

    return scores


def _select_clients_for_round(hospitals, profiles, previous_acc, top_k, selection_weights):
    scores = _compute_selection_scores(hospitals, profiles, previous_acc, selection_weights)
    ranked = sorted(hospitals, key=lambda h: scores[h], reverse=True)
    selected = ranked[:top_k]
    return selected, scores


def _update_trust(profiles, selected_hospitals, uploaded_hospitals, accuracies):
    selected_set = set(selected_hospitals)
    uploaded_set = set(uploaded_hospitals)

    for h, profile in profiles.items():
        trust = float(profile['trust'])
        if h in selected_set and h not in uploaded_set:
            trust = max(0.0, trust - 0.10)
        elif h in uploaded_set:
            acc = float(accuracies[h])
            bonus = 0.03 if acc >= 0.70 else 0.01
            trust = min(1.0, trust + bonus)
        else:
            trust = max(0.0, trust - 0.005)
        profile['trust'] = trust

def run_federated_round(
    epochs=12,
    key_bits=512,
    fast_encrypt=True,
    max_items_per_tensor=300,
    pos_weight_value=None,
    pred_threshold=0.50,
    min_recall_for_threshold=0.70,
    min_accuracy_for_threshold=0.70,
    use_blockchain=False,
    use_single_masking=True,
    masking_threshold=None,
    dropout_hospitals=None,
    mask_scale=1.0,
    client_selection_mode='all',
    selected_clients_count=None,
    selection_weights=None,
    previous_round_accuracy=None,
):
    round_start = time.perf_counter()

    base_dir = Path(__file__).resolve().parent
    dataset_meta = _infer_dataset_metadata(base_dir)

    env_meta = {
        'python_version': platform.python_version(),
        'torch_version': _safe_package_version('torch'),
        'numpy_version': _safe_package_version('numpy'),
        'pandas_version': _safe_package_version('pandas'),
        'phe_version': _safe_package_version('phe'),
        'cpu': platform.processor() or platform.machine(),
        'ram_gb': f"{_get_ram_gb():.2f}" if _get_ram_gb() is not None else 'unknown',
        'gpu': 'available' if torch.cuda.is_available() else 'not-used',
    }

    public_key, private_key = generate_paillier_keys(n_length=key_bits)

    hospitals = ['A', 'B', 'C', 'D', 'E']
    profiles = _build_client_profiles(hospitals)

    if selection_weights is None:
        selection_weights = {
            'quality': 0.45,
            'trust': 0.30,
            'reliability': 0.20,
            'latency': 0.20,
        }

    previous_round_accuracy = previous_round_accuracy or {}

    if selected_clients_count is None:
        selected_clients_count = max(3, (len(hospitals) * 3) // 5)
    selected_clients_count = max(1, min(selected_clients_count, len(hospitals)))

    if client_selection_mode == 'adaptive':
        selected_hospitals, selection_scores = _select_clients_for_round(
            hospitals,
            profiles,
            previous_acc=previous_round_accuracy,
            top_k=selected_clients_count,
            selection_weights=selection_weights,
        )
    else:
        selected_hospitals = hospitals.copy()
        selection_scores = {h: 0.0 for h in hospitals}

    dropout_set = set(dropout_hospitals or [])
    upload_hospitals = [h for h in selected_hospitals if h not in dropout_set]

    if masking_threshold is None:
        masking_threshold = (len(selected_hospitals) // 2) + 1

    if use_single_masking and len(upload_hospitals) < masking_threshold:
        raise ValueError(
            f"Active clients {len(upload_hospitals)} are below threshold {masking_threshold} for seed reconstruction"
        )

    x_points = {h: idx + 1 for idx, h in enumerate(hospitals)}

    seeds = {}
    share_sum_by_receiver = {}
    if use_single_masking:
        seeds = {h: generate_client_seed() for h in selected_hospitals}
        shares_by_sender = {
            sender: shamir_split(seeds[sender], list(x_points.values()), threshold=masking_threshold, prime=PRIME)
            for sender in selected_hospitals
        }
        for receiver in upload_hospitals:
            receiver_x = x_points[receiver]
            share_sum_by_receiver[receiver] = sum(
                shares_by_sender[sender][receiver_x] for sender in upload_hospitals
            ) % PRIME

    encrypted_updates = {}
    accuracies = {}
    confusion_matrices = {}
    ledger = PBFLBlockchain() if use_blockchain else None
    training_time_by_client = {}
    encryption_time_by_client = {}
    param_count = 0

    config_meta = {
        'learning_rate': 0.001,
        'batch_size': 32,
        'epochs': epochs,
        'client_count': len(hospitals),
        'client_ids': hospitals,
        'communication_rounds': 1,
        'client_selection_mode': client_selection_mode,
        'dropout': sorted(dropout_set) if dropout_set else 'None',
        'paillier': 'ON',
        'single_masking': 'ON' if use_single_masking else 'OFF',
        'shamir': 'ON' if use_single_masking else 'OFF',
        'blockchain': 'ON' if ledger is not None else 'OFF',
    }

    _print_results_section_header(dataset_meta, env_meta, config_meta)

    print("\n Federated Learning Started\n")
    print(f"Encryption mode: {'FAST' if fast_encrypt else 'FULL'} | key_bits={key_bits} | samples/tensor={max_items_per_tensor}")
    print(f"Training mode: threshold={pred_threshold} | pos_weight={pos_weight_value if pos_weight_value is not None else 'auto'}")
    print(f"Clinical objective: min_recall={min_recall_for_threshold} | min_accuracy={min_accuracy_for_threshold}")
    print(f"Client selection: {client_selection_mode} | selected={selected_hospitals}")
    if dropout_set:
        print(f"Dropout simulation: {sorted(dropout_set)}")
    if use_single_masking:
        print(f"Single masking: ON | threshold={masking_threshold} | mask_scale={mask_scale}")
    if ledger is not None:
        ledger.add_transaction(
            tx_type='client_selection',
            payload={
                'mode': client_selection_mode,
                'selected_clients_count': len(selected_hospitals),
                'selected_clients': selected_hospitals,
                'selection_scores': {h: round(selection_scores[h], 6) for h in hospitals},
                'selection_weights': selection_weights,
            },
        )
        print("Blockchain mode: ON")

    for h in selected_hospitals:
        train_start = time.perf_counter()
        weights, acc, confusion = train_local_model(
            hospital_id=h,
            epochs=epochs,
            pos_weight_value=pos_weight_value,
            pred_threshold=pred_threshold,
            min_recall_for_threshold=min_recall_for_threshold,
            min_accuracy_for_threshold=min_accuracy_for_threshold,
        )
        if param_count == 0:
            param_count = _count_model_parameters(weights)
        training_time_by_client[h] = time.perf_counter() - train_start

        accuracies[h] = acc
        confusion_matrices[h] = confusion

        encrypt_start = time.perf_counter()
        encrypted = encrypt_weights(
            public_key,
            weights,
            fast_mode=fast_encrypt,
            max_items_per_tensor=max_items_per_tensor,
        )

        if use_single_masking:
            encrypted = apply_single_mask(
                encrypted,
                seed=seeds[h],
                prime=PRIME,
                mask_scale=mask_scale,
            )
        encryption_time_by_client[h] = time.perf_counter() - encrypt_start

        if h not in upload_hospitals:
            print(f"⚠ Hospital {h} dropped before upload")
            continue

        encrypted_updates[h] = encrypted

        if ledger is not None:
            payload = {
                'hospital_id': h,
                'accuracy': round(float(acc), 6),
                'confusion': confusion,
                'encrypted_summary': _summarize_encrypted_update(encrypted),
            }
            if use_single_masking:
                payload['seed_share_sum'] = int(share_sum_by_receiver[h])

            ledger.add_transaction(
                tx_type='local_model_update',
                payload=payload,
            )

        print(f"🔒 Hospital {h} | Acc: {acc*100:.2f}%\n")

    print("\n📊 FINAL ACCURACY\n")

    if not encrypted_updates:
        raise RuntimeError("No client uploads received for aggregation")

    avg = sum(accuracies[h] for h in encrypted_updates.keys()) / len(encrypted_updates)

    for h in encrypted_updates.keys():
        print(f"{h}: {accuracies[h]*100:.2f}%")
        cm = confusion_matrices[h]
        print(f"    TN={cm['tn']}  FP={cm['fp']}  FN={cm['fn']}  TP={cm['tp']}")

    print(f"\n🔥 Average: {avg*100:.2f}%")

    _update_trust(profiles, selected_hospitals, upload_hospitals, accuracies)

    aggregation_start = time.perf_counter()
    aggregated_global = aggregate_encrypted_updates(encrypted_updates.values())
    if use_single_masking:
        reconstruction_points = [
            (x_points[h], share_sum_by_receiver[h])
            for h in upload_hospitals[:masking_threshold]
        ]
        summed_seed = shamir_reconstruct(reconstruction_points, prime=PRIME)
        aggregated_global = remove_single_mask(
            aggregated_global,
            summed_seed=summed_seed,
            prime=PRIME,
            mask_scale=mask_scale,
        )
    else:
        summed_seed = None
    aggregation_sec = time.perf_counter() - aggregation_start

    if ledger is not None:
        ledger.add_transaction(
            tx_type='global_aggregation',
            payload={
                'average_accuracy': round(float(avg), 6),
                'hospital_count': len(encrypted_updates),
                'max_accuracy': round(float(max(accuracies[h] for h in encrypted_updates.keys())), 6),
                'min_accuracy': round(float(min(accuracies[h] for h in encrypted_updates.keys())), 6),
                'mean_accuracy': round(float(mean(accuracies[h] for h in encrypted_updates.keys())), 6),
                'single_masking': bool(use_single_masking),
                'seed_sum_reconstructed': int(summed_seed) if summed_seed is not None else None,
                'aggregated_layers': len(aggregated_global),
                'selected_clients': selected_hospitals,
            },
        )
        block = ledger.add_block(metadata={'round': 1})
        print(f"\nBlockchain block committed | index={block['index']} | tx={len(block['transactions'])}")

    total_train_sec = sum(training_time_by_client.values())
    total_encrypt_sec = sum(encryption_time_by_client.values())
    round_total_sec = time.perf_counter() - round_start

    timing = {
        'round_total_sec': round_total_sec,
        'total_train_sec': total_train_sec,
        'total_encrypt_sec': total_encrypt_sec,
        'aggregation_sec': aggregation_sec,
    }

    complexity_meta = {
        'epochs': epochs,
        'samples': dataset_meta['samples'],
        'features': dataset_meta['features'],
        'clients': len(upload_hospitals),
        'parameters': param_count,
    }

    _print_results_footer(
        confusion_matrices=confusion_matrices,
        uploaded_hospitals=list(encrypted_updates.keys()),
        accuracies=accuracies,
        timing=timing,
        complexity_meta=complexity_meta,
    )

    return encrypted_updates, private_key, accuracies, confusion_matrices


if __name__ == "__main__":
    run_federated_round()