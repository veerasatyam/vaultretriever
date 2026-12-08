"""Two users, real FastAPI app in process, encrypted upload -> ask -> share -> ask."""
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.client import ServerClient
from app.device import Device
from server.main import create_app
from vault.crypto.ckks import HEParams
from vault.embed import HashEmbedder

DOCS = Path(__file__).resolve().parents[1] / "data" / "sample_docs"


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("vr")
    sc = ServerClient(http=TestClient(create_app(tmp / "server")))
    alice = Device(tmp / "alice", sc, embedder=HashEmbedder())
    bob = Device(tmp / "bob", sc, embedder=HashEmbedder())
    alice.create_account("alice", "correct horse", HEParams.test())
    bob.create_account("bob", "battery staple", HEParams.test())
    for f in sorted(DOCS.glob("*.txt")):
        alice.add_document(f.stem, f.read_text())
    return tmp, sc, alice, bob


def test_ask_answers_from_right_document(world):
    _, _, alice, _ = world
    a = alice.ask("What HbA1c target should most adults with diabetes have?")
    assert a.sources and a.sources[0].title == "clinic_diabetes_guideline"
    assert "7.0 percent" in a.answer
    assert a.stats["complete"]


def test_response_size_independent_of_matches(world):
    _, _, alice, _ = world
    hit = alice.ask("How many months of notice to end a periodic tenancy?")
    miss = alice.ask("zebra saxophone volcano origami")
    assert hit.sources and not miss.sources
    assert hit.stats["response_bytes"] == miss.stats["response_bytes"]


def test_server_holds_no_plaintext(world):
    tmp, sc, _, _ = world
    blob = b"".join(p.read_bytes() for p in (tmp / "server").glob("*") if p.is_file())
    for needle in (b"metformin", b"tenancy", b"failover", b"clinic_diabetes_guideline"):
        assert needle not in blob
    view = sc.server_view()
    assert view["rows"] > 0 and view["row_bytes"] == 544


def test_sharing(world):
    _, _, alice, bob = world
    assert bob.ask("What is the hotel limit per night in capital cities?").sources == []
    doc = next(k for k, v in alice.documents().items() if v == "travel_expense_rules")
    alice.share(doc, "bob")
    assert bob.refresh_keys() == 1
    a = bob.ask("What is the hotel limit per night in capital cities?")
    assert a.sources and a.sources[0].title == "travel_expense_rules"


def test_vault_persists_and_locks(world):
    tmp, sc, alice, _ = world
    again = Device(tmp / "alice", sc, embedder=HashEmbedder())
    with pytest.raises(Exception):
        again.unlock("wrong passphrase")
    again.unlock("correct horse")
    assert len(again.documents()) == len(alice.documents())
    assert again.ask("Why did automated failover not trigger?").sources[0].title == "server_incident_report"
