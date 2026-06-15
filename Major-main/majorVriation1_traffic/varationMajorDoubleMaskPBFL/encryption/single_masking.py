from __future__ import annotations

import math
import random
from functools import reduce

import numpy as np

PRIME = 2_147_483_647


def generate_client_seed() -> int:
    return random.SystemRandom().randrange(1, PRIME)


def _layer_pattern(layer_name: str, length: int) -> np.ndarray:
    seed = abs(hash((layer_name, length))) % (2**32)
    rng = np.random.default_rng(seed)
    base = rng.uniform(-1.0, 1.0, size=length).astype(np.float64)
    base[np.abs(base) < 1e-6] = 1e-6
    return base


def _apply_seed_mask(values: list[float], layer_name: str, seed: int, mask_scale: float) -> list[float]:
    pattern = _layer_pattern(layer_name, len(values))
    return [float(v + (seed * mask_scale * pattern[idx])) for idx, v in enumerate(values)]


def _remove_seed_mask(values: list[float], layer_name: str, seed: int, mask_scale: float) -> list[float]:
    pattern = _layer_pattern(layer_name, len(values))
    return [float(v - (seed * mask_scale * pattern[idx])) for idx, v in enumerate(values)]


def apply_single_mask(encrypted_update, seed: int, prime: int = PRIME, mask_scale: float = 1.0):
    masked = {}
    for layer_name, layer_value in encrypted_update.items():
        values = list(layer_value.get('encrypted', []))
        masked[layer_name] = dict(layer_value)
        masked[layer_name]['encrypted'] = _apply_seed_mask(values, layer_name, seed % prime, mask_scale)
    return masked


def remove_single_mask(encrypted_update, summed_seed: int, prime: int = PRIME, mask_scale: float = 1.0):
    unmasked = {}
    for layer_name, layer_value in encrypted_update.items():
        values = list(layer_value.get('encrypted', []))
        unmasked[layer_name] = dict(layer_value)
        unmasked[layer_name]['encrypted'] = _remove_seed_mask(values, layer_name, summed_seed % prime, mask_scale)
    return unmasked


def aggregate_encrypted_updates(encrypted_updates):
    updates = list(encrypted_updates)
    if not updates:
        return {}

    aggregated = {}
    for layer_name in updates[0].keys():
        layer_vectors = [list(update[layer_name].get('encrypted', [])) for update in updates]
        max_len = max(len(vec) for vec in layer_vectors)
        padded = [vec + [0.0] * (max_len - len(vec)) for vec in layer_vectors]
        averaged = [sum(vec[idx] for vec in padded) / len(padded) for idx in range(max_len)]
        aggregated[layer_name] = {
            'encrypted': averaged,
            'shape': updates[0][layer_name].get('shape'),
            'original_length': updates[0][layer_name].get('original_length', max_len),
            'sampled': any(update[layer_name].get('sampled', False) for update in updates),
        }
    return aggregated


def shamir_split(secret: int, x_values: list[int], threshold: int, prime: int = PRIME):
    rng = random.SystemRandom()
    coeffs = [secret % prime] + [rng.randrange(0, prime) for _ in range(max(0, threshold - 1))]

    def eval_poly(x: int) -> int:
        total = 0
        for power, coeff in enumerate(coeffs):
            total = (total + coeff * pow(x, power, prime)) % prime
        return total

    return {x: eval_poly(x) for x in x_values}


def shamir_reconstruct(points, prime: int = PRIME):
    points = list(points)
    if not points:
        return 0

    secret = 0
    for i, (x_i, y_i) in enumerate(points):
        num = 1
        den = 1
        for j, (x_j, _) in enumerate(points):
            if i == j:
                continue
            num = (num * (-x_j)) % prime
            den = (den * (x_i - x_j)) % prime
        lagrange = num * pow(den, -1, prime)
        secret = (prime + secret + y_i * lagrange) % prime
    return secret