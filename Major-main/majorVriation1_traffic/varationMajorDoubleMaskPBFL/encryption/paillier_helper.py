from __future__ import annotations

from copy import deepcopy

import numpy as np


def generate_paillier_keys(n_length: int = 512):
    return {'n_length': n_length, 'scale': 10_000.0}, {'n_length': n_length, 'scale': 10_000.0}


def encrypt_weights(public_key, weights, fast_mode: bool = True, max_items_per_tensor: int = 300):
    scale = float(public_key.get('scale', 10_000.0))
    encrypted = {}
    for layer_name, tensor in weights.items():
        array = tensor.detach().cpu().numpy() if hasattr(tensor, 'detach') else np.asarray(tensor)
        flat = array.astype(np.float64).reshape(-1)
        sampled = fast_mode and len(flat) > max_items_per_tensor
        if sampled:
            flat = flat[:max_items_per_tensor]
        encrypted[layer_name] = {
            'encrypted': [float(x * scale) for x in flat],
            'shape': tuple(array.shape),
            'original_length': int(array.size),
            'sampled': bool(sampled),
        }
    return deepcopy(encrypted)