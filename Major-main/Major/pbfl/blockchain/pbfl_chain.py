from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from typing import Any, Dict, List


class PBFLBlockchain:
    """Minimal blockchain ledger for federated update traceability."""

    def __init__(self) -> None:
        self.pending_transactions: List[Dict[str, Any]] = []
        self.chain: List[Dict[str, Any]] = []
        self._create_genesis_block()

    def _utc_now(self) -> str:
        return datetime.now(timezone.utc).isoformat()

    def _hash_payload(self, payload: Dict[str, Any]) -> str:
        serialized = json.dumps(payload, sort_keys=True, default=str).encode("utf-8")
        return hashlib.sha256(serialized).hexdigest()

    def _create_genesis_block(self) -> None:
        genesis = {
            "index": 0,
            "timestamp": self._utc_now(),
            "previous_hash": "0" * 64,
            "transactions": [],
        }
        genesis["hash"] = self._hash_payload(genesis)
        self.chain.append(genesis)

    def add_transaction(self, tx_type: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        tx = {
            "tx_type": tx_type,
            "payload": payload,
            "timestamp": self._utc_now(),
        }
        tx["tx_hash"] = self._hash_payload(tx)
        self.pending_transactions.append(tx)
        return tx

    def add_block(self, metadata: Dict[str, Any] | None = None) -> Dict[str, Any]:
        metadata = metadata or {}
        block = {
            "index": len(self.chain),
            "timestamp": self._utc_now(),
            "previous_hash": self.chain[-1]["hash"],
            "transactions": self.pending_transactions.copy(),
            "metadata": metadata,
        }
        block["hash"] = self._hash_payload(block)
        self.chain.append(block)
        self.pending_transactions = []
        return block

    def last_block(self) -> Dict[str, Any]:
        return self.chain[-1]
