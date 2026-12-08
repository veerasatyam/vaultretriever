"""One-command demo without a browser: starts an in-process server, creates a user,
uploads the sample documents and asks a few questions under encryption.

    python scripts/demo_cli.py            # 128-bit parameters (ring 2^15), ~10-20 s per question
    python scripts/demo_cli.py --fast     # small insecure ring for a quick look
"""
from __future__ import annotations

import argparse
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fastapi.testclient import TestClient  # noqa: E402

from app.client import ServerClient  # noqa: E402
from app.device import Device  # noqa: E402
from app.generator import get_generator  # noqa: E402
from server.main import create_app  # noqa: E402
from vault.crypto.ckks import HEParams  # noqa: E402
from vault.embed import get_embedder  # noqa: E402

QUESTIONS = [
    "What HbA1c target should most adults with diabetes have?",
    "How much notice is needed to end a periodic tenancy?",
    "Why did the automated database failover not trigger?",
    "How long should you rinse your eyes after a chemical splash?",
    "What is the recipe for sourdough bread?",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fast", action="store_true", help="insecure small ring, for a quick look only")
    ap.add_argument("--embedder", default="auto")
    ap.add_argument("--generator", default="extractive")
    ap.add_argument("--docs", default=str(ROOT / "data" / "sample_docs"))
    a = ap.parse_args()
    tmp = Path(tempfile.mkdtemp(prefix="vaultretriever-"))
    server = ServerClient(http=TestClient(create_app(tmp / "server")))
    dev = Device(tmp / "device", server, embedder=get_embedder(a.embedder), generator=get_generator(a.generator))
    print(f"embedder: {dev.embedder.name}   generator: {dev.generator.name}")
    t = time.time()
    info = dev.create_account("demo", "demo passphrase", HEParams.test() if a.fast else HEParams())
    print(f"CKKS keys generated in {info['keygen_seconds']:.1f}s; evaluation keys uploaded: {info['bundle_bytes'] / 1e6:.0f} MB")
    for f in sorted(Path(a.docs).glob("*.txt")):
        r = dev.add_document(f.stem, f.read_text())
        print(f"uploaded {f.name}: {r['chunks']} encrypted chunks")
    print(f"setup {time.time() - t:.1f}s\n")
    for q in QUESTIONS:
        t = time.time()
        ans = dev.ask(q)
        st = ans.stats
        print(f"Q: {q}\nA: {ans.answer}")
        for s in ans.sources:
            print(f"   [{s.n}] {s.title} (chunk {s.chunk_index}, mask {s.scale})")
        print(f"   {time.time() - t:.1f}s | sent {st['request_bytes'] / 1e6:.1f} MB, received {st['response_bytes'] / 1e6:.2f} MB "
              f"| server {st['server']['timings']['total']:.1f}s over {st['server']['B']} encrypted chunks\n")
    print(f"server data (ciphertext only) in {tmp / 'server'}")


if __name__ == "__main__":
    main()
