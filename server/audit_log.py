"""Records exactly what the server receives and sends, for the "what the server sees" panel."""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path


def fingerprint(b: bytes, n: int = 24) -> dict:
    return {"bytes": len(b), "sha256": hashlib.sha256(b).hexdigest()[:16], "head_hex": b[:n].hex()}


class AuditLog:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def record(self, event: str, **fields):
        entry = {"time": time.strftime("%Y-%m-%dT%H:%M:%S"), "event": event, **fields}
        with self.path.open("a") as f:
            f.write(json.dumps(entry) + "\n")
        return entry

    def tail(self, n: int = 50) -> list[dict]:
        if not self.path.exists():
            return []
        lines = self.path.read_text().splitlines()[-n:]
        return [json.loads(x) for x in lines]
