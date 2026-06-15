from statistics import mean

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


def run_federated_round(
    epochs=5,
    key_bits=512,
    fast_encrypt=True,
    max_items_per_tensor=300,
    pos_weight_value=4.0,
    pred_threshold=0.35,
    min_recall_for_threshold=0.90,
    min_accuracy_for_threshold=0.80,
    use_blockchain=True,
    use_single_masking=True,
    masking_threshold=None,
    dropout_hospitals=None,
    mask_scale=1.0,
    use_double_masking=True,
    server_mask_scale=1.0,
):

    public_key, private_key = generate_paillier_keys(n_length=key_bits)

    hospitals = ['A', 'B', 'C', 'D', 'E']
    dropout_set = set(dropout_hospitals or [])
    upload_hospitals = [h for h in hospitals if h not in dropout_set]

    if masking_threshold is None:
        masking_threshold = (len(hospitals) // 2) + 1

    if use_single_masking and len(upload_hospitals) < masking_threshold:
        raise ValueError(
            f"Active clients {len(upload_hospitals)} are below threshold {masking_threshold} for seed reconstruction"
        )

    x_points = {h: idx + 1 for idx, h in enumerate(hospitals)}

    client_seeds = {}
    server_seeds = {}
    share_sum_by_receiver = {}
    if use_single_masking:
        client_seeds = {h: generate_client_seed() for h in hospitals}
        server_seeds = {h: generate_client_seed() for h in hospitals} if use_double_masking else {h: 0 for h in hospitals}

        shares_by_sender = {
            sender: shamir_split(client_seeds[sender], list(x_points.values()), threshold=masking_threshold, prime=PRIME)
            for sender in hospitals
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

    print("\n🚀 Federated Learning Started\n")
    print(f"Encryption mode: {'FAST' if fast_encrypt else 'FULL'} | key_bits={key_bits} | samples/tensor={max_items_per_tensor}")
    print(f"Training mode: threshold={pred_threshold} | pos_weight={pos_weight_value if pos_weight_value is not None else 'auto'}")
    print(f"Clinical objective: min_recall={min_recall_for_threshold} | min_accuracy={min_accuracy_for_threshold}")
    if dropout_set:
        print(f"Dropout simulation: {sorted(dropout_set)}")
    if use_single_masking:
        print(f"Single masking: ON | threshold={masking_threshold} | mask_scale={mask_scale}")
    if use_double_masking:
        print(f"Double masking: ON | server_mask_scale={server_mask_scale}")
    if ledger is not None:
        print("Blockchain mode: ON")

    for h in hospitals:
        weights, acc, confusion = train_local_model(
            hospital_id=h,
            epochs=epochs,
            pos_weight_value=pos_weight_value,
            pred_threshold=pred_threshold,
            min_recall_for_threshold=min_recall_for_threshold,
            min_accuracy_for_threshold=min_accuracy_for_threshold,
        )

        accuracies[h] = acc
        confusion_matrices[h] = confusion

        encrypted = encrypt_weights(
            public_key,
            weights,
            fast_mode=fast_encrypt,
            max_items_per_tensor=max_items_per_tensor,
        )

        if use_single_masking:
            encrypted = apply_single_mask(
                encrypted,
                seed=client_seeds[h],
                prime=PRIME,
                mask_scale=mask_scale,
            )

        if use_double_masking:
            encrypted = apply_single_mask(
                encrypted,
                seed=server_seeds[h],
                prime=PRIME,
                mask_scale=server_mask_scale,
            )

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
            if use_double_masking:
                payload['server_seed'] = int(server_seeds[h])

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
        if use_double_masking:
            summed_server_seed = sum(server_seeds[h] for h in upload_hospitals) % PRIME
            aggregated_global = remove_single_mask(
                aggregated_global,
                summed_seed=summed_server_seed,
                prime=PRIME,
                mask_scale=server_mask_scale,
            )
    else:
        summed_seed = None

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
                'double_masking': bool(use_double_masking),
                'seed_sum_reconstructed': int(summed_seed) if summed_seed is not None else None,
                'aggregated_layers': len(aggregated_global),
            },
        )
        block = ledger.add_block(metadata={'round': 1})
        print(f"\nBlockchain block committed | index={block['index']} | tx={len(block['transactions'])}")

    # Print per-client precision/recall/F1 and aggregated metrics for comparison
    print("\nPer-client classification metrics")
    print("Hospital | Accuracy | Precision | Recall | F1 | TN FP FN TP")

    total_tn = total_fp = total_fn = total_tp = 0
    for h in encrypted_updates.keys():
        cm = confusion_matrices[h]
        tn = int(cm.get('tn', 0))
        fp = int(cm.get('fp', 0))
        fn = int(cm.get('fn', 0))
        tp = int(cm.get('tp', 0))
        acc = accuracies.get(h, 0.0)
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0

        total_tn += tn
        total_fp += fp
        total_fn += fn
        total_tp += tp

        print(f"{h:>8} | {acc*100:7.2f}% | {precision:0.4f} | {recall:0.4f} | {f1:0.4f} | {tn} {fp} {fn} {tp}")

    overall_total = total_tn + total_fp + total_fn + total_tp
    overall_acc = (total_tn + total_tp) / overall_total if overall_total else 0.0
    overall_precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) else 0.0
    overall_recall = total_tp / (total_tp + total_fn) if (total_tp + total_fn) else 0.0
    overall_f1 = (2 * overall_precision * overall_recall / (overall_precision + overall_recall)) if (overall_precision + overall_recall) else 0.0

    print("\nOverall aggregated classification metrics")
    print(f"Accuracy: {overall_acc*100:0.2f}% | Precision: {overall_precision:0.4f} | Recall: {overall_recall:0.4f} | F1: {overall_f1:0.4f}")
    print(f"Aggregated confusion: TN={total_tn} FP={total_fp} FN={total_fn} TP={total_tp}")

    return encrypted_updates, private_key, accuracies, confusion_matrices


if __name__ == "__main__":
    run_federated_round()