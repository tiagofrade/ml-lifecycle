"""Runs without downloads: the encoder and the heads are small fakes."""

import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import server
from benchmark import build_workload


class FakeEncoder:
    """The embedding of "3" is [3.0], so every answer can be checked."""

    def __init__(self):
        self.encoded = []

    def encode(self, texts, **_):
        if "boom" in texts:
            raise RuntimeError("encoder failed")
        self.encoded += texts
        return np.array([[float(t)] for t in texts])


class FakeHead:
    def __init__(self, offset):
        self.offset = offset

    def predict(self, x):
        return x[:, 0].astype(int) + self.offset


def make_client(mode, wait=100):
    encoder = FakeEncoder()
    app = server.create_app(encoder, {"a": FakeHead(0), "b": FakeHead(1)},
                            [f"class{i}" for i in range(50)], mode, 16, wait)
    return TestClient(app), encoder


def ask(client, text, model_id="a"):
    return client.post("/predict", json={"text": text, "model_id": model_id})


@pytest.mark.parametrize("mode", server.MODES)
def test_concurrent_requests_get_their_own_answer(mode):
    client, _ = make_client(mode, wait=20)
    jobs = [(str(i % 20), "ab"[i % 2]) for i in range(60)]
    with client, ThreadPoolExecutor(20) as pool:
        answers = list(pool.map(lambda job: ask(client, *job).json()["prediction"], jobs))
    assert answers == [f"class{int(t) + (m == 'b')}" for t, m in jobs]


@pytest.mark.parametrize("mode, encoded", [("baseline", 3), ("batching", 2), ("sharing", 1)])
def test_each_mode_reuses_what_it_should(mode, encoded):
    client, encoder = make_client(mode, wait=1)
    with client:
        ask(client, "1", "a")
        ask(client, "1", "a")  # same text and head: prediction cache
        ask(client, "1", "b")  # same text, other head: embedding cache
    assert len(encoder.encoded) == encoded


def test_duplicates_in_one_batch_are_encoded_once():
    client, encoder = make_client("sharing", wait=300)
    with client, ThreadPoolExecutor(8) as pool:
        list(pool.map(lambda i: ask(client, "5", "ab"[i % 2]), range(8)))
    assert encoder.encoded == ["5"]


def test_eviction_during_a_batch(monkeypatch):
    monkeypatch.setattr(server, "CACHE_SIZE", 2)
    client, _ = make_client("sharing", wait=200)
    with client, ThreadPoolExecutor(10) as pool:
        answers = list(pool.map(lambda i: ask(client, str(i)).json()["prediction"], range(10)))
    assert answers == [f"class{i}" for i in range(10)]


@pytest.mark.parametrize("mode", server.MODES)
def test_server_survives_an_encoder_failure(mode):
    client, _ = make_client(mode, wait=1)
    with client:
        assert ask(client, "boom").status_code == 500
        assert ask(client, "2").json()["prediction"] == "class2"


def test_unknown_model():
    client, _ = make_client("sharing", wait=1)
    with client:
        assert ask(client, "1", "nope").status_code == 404


def test_workload_repeats_only_when_asked():
    texts = [f"t{i}" for i in range(2000)]
    unique = [p["text"] for _, p in build_workload(texts, 20, 30, 0.0)]
    assert len(set(unique)) == len(unique)
    mixed = [p["text"] for _, p in build_workload(texts, 20, 30, 0.2)]
    assert 0.1 < 1 - len(set(mixed)) / len(mixed) < 0.25
