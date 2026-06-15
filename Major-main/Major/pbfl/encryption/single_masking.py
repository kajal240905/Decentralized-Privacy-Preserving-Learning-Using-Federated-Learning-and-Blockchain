from __future__ import annotations

import hashlib
import secrets
from typing import Dict, Iterable, List, Tuple

# A reasonably large prime for finite-field Shamir operations.
PRIME = 2147483647


def generate_client_seed(upper: int = 10000) -> int:
    if upper <= 1:
        raise ValueError("upper must be greater than 1")
    return secrets.randbelow(upper - 1) + 1


def _base_value(layer_name: str, index: int) -> float:
    digest = hashlib.sha256(f"{layer_name}:{index}".encode("utf-8")).digest()
    v = int.from_bytes(digest[:8], "big") / float(2**64)
    return (2.0 * v) - 1.0


def _mask_value(seed: int, layer_name: str, index: int, prime: int, mask_scale: float) -> float:
    return (float(seed) / float(prime)) * _base_value(layer_name, index) * mask_scale


def apply_single_mask(
    encrypted_update: Dict,
    seed: int,
    prime: int = PRIME,
    mask_scale: float = 1.0,
) -> Dict:
    masked = {}
    for layer_name, layer_value in encrypted_update.items():
        enc_values = layer_value["encrypted"]
        masked_values = [
            enc + _mask_value(seed, layer_name, idx, prime, mask_scale)
            for idx, enc in enumerate(enc_values)
        ]

        masked[layer_name] = {
            **layer_value,
            "encrypted": masked_values,
        }
    return masked


def remove_single_mask(
    aggregated_masked_update: Dict,
    summed_seed: int,
    prime: int = PRIME,
    mask_scale: float = 1.0,
) -> Dict:
    unmasked = {}
    for layer_name, layer_value in aggregated_masked_update.items():
        enc_values = layer_value["encrypted"]
        unmasked_values = [
            enc + (-_mask_value(summed_seed, layer_name, idx, prime, mask_scale))
            for idx, enc in enumerate(enc_values)
        ]

        unmasked[layer_name] = {
            **layer_value,
            "encrypted": unmasked_values,
        }
    return unmasked


def aggregate_encrypted_updates(client_updates: Iterable[Dict]) -> Dict:
    updates = list(client_updates)
    if not updates:
        raise ValueError("No updates to aggregate")

    first = updates[0]
    aggregated = {
        layer_name: {
            **layer_value,
            "encrypted": list(layer_value["encrypted"]),
        }
        for layer_name, layer_value in first.items()
    }

    for update in updates[1:]:
        for layer_name, layer_value in update.items():
            current = layer_value["encrypted"]
            base = aggregated[layer_name]["encrypted"]
            if len(base) != len(current):
                raise ValueError(f"Mismatched encrypted vector length for layer {layer_name}")
            aggregated[layer_name]["encrypted"] = [a + b for a, b in zip(base, current)]

    return aggregated


def _poly_eval(coeffs: List[int], x: int, prime: int) -> int:
    acc = 0
    power = 1
    for c in coeffs:
        acc = (acc + (c * power)) % prime
        power = (power * x) % prime
    return acc


def shamir_split(secret: int, x_points: List[int], threshold: int, prime: int = PRIME) -> Dict[int, int]:
    if threshold < 1:
        raise ValueError("threshold must be >= 1")
    if threshold > len(x_points):
        raise ValueError("threshold cannot exceed number of x points")

    coeffs = [secret % prime]
    for _ in range(threshold - 1):
        coeffs.append(secrets.randbelow(prime - 1) + 1)

    shares = {x: _poly_eval(coeffs, x, prime) for x in x_points}
    return shares


def shamir_reconstruct(points: List[Tuple[int, int]], prime: int = PRIME) -> int:
    if not points:
        raise ValueError("No points provided for reconstruction")

    secret = 0
    for j, (xj, yj) in enumerate(points):
        numerator = 1
        denominator = 1
        for m, (xm, _) in enumerate(points):
            if m == j:
                continue
            numerator = (numerator * (-xm)) % prime
            denominator = (denominator * (xj - xm)) % prime

        inv_denominator = pow(denominator, -1, prime)
        lagrange_at_zero = (numerator * inv_denominator) % prime
        secret = (secret + (yj * lagrange_at_zero)) % prime

    return secret
