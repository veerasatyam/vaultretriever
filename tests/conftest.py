import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vault.crypto.ckks import CKKSClient, CKKSEvaluator, HEParams  # noqa: E402
from vault.crypto.he_thread import run_he  # noqa: E402


@pytest.fixture(scope="session")
def he():
    """Small insecure ring (2^13) so the suite runs in a few minutes; the pipeline is identical."""
    client = run_he(CKKSClient.create, HEParams.test())
    return client, run_he(CKKSEvaluator.from_client, client)
