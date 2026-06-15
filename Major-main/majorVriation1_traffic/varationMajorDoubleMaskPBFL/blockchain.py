from __future__ import annotations

from dataclasses import dataclass, field
from hashlib import sha256
from time import time


@dataclass
class PBFLBlockchain:
    chain: list[dict] = field(default_factory=list)
    pending_transactions: list[dict] = field(default_factory=list)

    def add_transaction(self, tx_type: str, payload: dict) -> None:
        self.pending_transactions.append(
            {
                'type': tx_type,
                'payload': payload,
                'timestamp': time(),
            }
        )

    def add_block(self, metadata: dict | None = None) -> dict:
        block = {
            'index': len(self.chain) + 1,
            'timestamp': time(),
            'transactions': self.pending_transactions.copy(),
            'metadata': metadata or {},
            'previous_hash': self.chain[-1]['hash'] if self.chain else '0' * 64,
        }
        block['hash'] = sha256(repr(block).encode('utf-8')).hexdigest()
        self.chain.append(block)
        self.pending_transactions.clear()
        return block