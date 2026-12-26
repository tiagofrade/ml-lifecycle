"""
Text classification server: one shared encoder, four interchangeable heads.

SERVING_MODE selects the configuration to run:
  baseline   one request at a time, no caching
  batching   micro-batching + prediction cache
  sharing    batching + embedding cache + in-batch deduplication

MAX_BATCH_SIZE and MAX_WAIT_MS tune the batcher.

  SERVING_MODE=sharing uvicorn server:create_app --factory --port 8000
"""

import asyncio
import json
import os
from contextlib import asynccontextmanager
from pathlib import Path

import joblib
import numpy as np
import torch
from cachetools import LRUCache
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from mlp import MLP

ROOT = Path(__file__).resolve().parent
MODES = ("baseline", "batching", "sharing")
CACHE_SIZE = 1000


class PredictRequest(BaseModel):
    text: str
    model_id: str


def load_models():
    models = {}
    for json_file in sorted((ROOT / "registry").glob("*.json")):
        meta = json.loads(json_file.read_text())
        path = ROOT / meta["model_path"]
        if meta["model_id"] == "mlp":
            model = MLP()
            model.load_state_dict(torch.load(path, map_location="cpu"))
            model.eval()
        else:
            model = joblib.load(path)
        models[meta["model_id"]] = model
        print(f"  Loaded {meta['model_id']} (acc={meta['accuracy']:.4f})")
    if not models:
        raise RuntimeError("Empty registry: run scripts/train_models.py first")
    return models


def load_encoder():
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")


class Engine:
    """Owns the queue, the caches and the model calls."""

    def __init__(self, encoder, models, target_names, mode, max_batch_size, max_wait_ms):
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
        self.encoder, self.models, self.target_names = encoder, models, target_names
        self.mode = mode
        self.max_batch_size = 1 if mode == "baseline" else max_batch_size
        self.max_wait_ms = max_wait_ms
        self.queue = asyncio.Queue()
        self.reset()

    def reset(self):
        self.prediction_cache = LRUCache(CACHE_SIZE)
        self.embedding_cache = LRUCache(CACHE_SIZE)
        self.stats = dict.fromkeys(
            ("prediction_hits", "prediction_misses", "embedding_hits", "texts_encoded", "batches"), 0
        )

    async def submit(self, request):
        future = asyncio.get_running_loop().create_future()
        await self.queue.put((future, request))
        return await future

    async def collect_batch(self):
        """Wait for a first request, then gather more until the batch is full or time is up."""
        batch = [await self.queue.get()]
        loop = asyncio.get_running_loop()
        deadline = loop.time() + self.max_wait_ms / 1000
        while len(batch) < self.max_batch_size:
            try:
                batch.append(await asyncio.wait_for(self.queue.get(), deadline - loop.time()))
            except asyncio.TimeoutError:
                break
        return batch

    async def worker(self):
        while True:
            batch = await self.collect_batch()
            try:
                # In a thread, so new requests can queue up while the models run
                results = await asyncio.to_thread(self.process, [r for _, r in batch])
            except Exception as error:
                # A failed batch must not take the worker (and every later request) down
                results = [error] * len(batch)
            for (future, _), result in zip(batch, results):
                if future.done():
                    continue
                if isinstance(result, Exception):
                    future.set_exception(result)
                else:
                    future.set_result(result)

    def process(self, requests):
        self.stats["batches"] += 1
        results = [None] * len(requests)
        pending = []
        for i, request in enumerate(requests):
            key = (request.model_id, request.text)
            if self.mode != "baseline" and key in self.prediction_cache:
                self.stats["prediction_hits"] += 1
                results[i] = self.prediction_cache[key]
            else:
                self.stats["prediction_misses"] += 1
                pending.append(i)
        if not pending:
            return results

        embeddings = self.embed([requests[i].text for i in pending])

        # One call per head, covering every request in the batch that needs it
        by_model = {}
        for row, i in enumerate(pending):
            by_model.setdefault(requests[i].model_id, []).append((row, i))
        for model_id, items in by_model.items():
            classes = self.predict(model_id, embeddings[[row for row, _ in items]])
            for (_, i), cls in zip(items, classes):
                results[i] = self.target_names[int(cls)]
                if self.mode != "baseline":
                    self.prediction_cache[(model_id, requests[i].text)] = results[i]
        return results

    def embed(self, texts):
        if self.mode != "sharing":
            return self.encode(texts)
        # `known` keeps this batch's embeddings even if the LRU evicts them meanwhile
        known, new = {}, []
        for text in dict.fromkeys(texts):
            if text in self.embedding_cache:
                self.stats["embedding_hits"] += 1
                known[text] = self.embedding_cache[text]
            else:
                new.append(text)
        if new:
            for text, embedding in zip(new, self.encode(new)):
                known[text] = self.embedding_cache[text] = embedding
        return np.stack([known[text] for text in texts])

    def encode(self, texts):
        self.stats["texts_encoded"] += len(texts)
        return np.asarray(
            self.encoder.encode(texts, batch_size=len(texts), show_progress_bar=False)
        )

    def predict(self, model_id, embeddings):
        model = self.models[model_id]
        if isinstance(model, torch.nn.Module):
            with torch.no_grad():
                return model(torch.as_tensor(embeddings, dtype=torch.float32)).argmax(1).numpy()
        return model.predict(embeddings)


def create_app(encoder=None, models=None, target_names=None, mode=None,
               max_batch_size=None, max_wait_ms=None):
    engine = Engine(
        encoder=encoder or load_encoder(),
        models=models or load_models(),
        target_names=target_names or json.loads((ROOT / "data" / "target_names.json").read_text()),
        mode=mode or os.getenv("SERVING_MODE", "sharing"),
        max_batch_size=max_batch_size or int(os.getenv("MAX_BATCH_SIZE", 16)),
        max_wait_ms=float(os.getenv("MAX_WAIT_MS", 50)) if max_wait_ms is None else max_wait_ms,
    )

    @asynccontextmanager
    async def lifespan(app):
        task = asyncio.create_task(engine.worker())
        yield
        task.cancel()

    app = FastAPI(title="Model serving", lifespan=lifespan)
    app.state.engine = engine

    @app.post("/predict")
    async def predict(request: PredictRequest):
        if request.model_id not in engine.models:
            raise HTTPException(404, f"Unknown model_id, use one of {sorted(engine.models)}")
        try:
            prediction = await engine.submit(request)
        except Exception as error:
            raise HTTPException(500, "Prediction failed") from error
        return {"prediction": prediction, "model_id": request.model_id}

    @app.get("/metrics")
    async def metrics():
        return {"mode": engine.mode, "queued": engine.queue.qsize(), **engine.stats}

    @app.post("/reset")
    async def reset():
        """Empty the caches and counters, so benchmark runs do not affect each other."""
        engine.reset()
        return {"status": "ok"}

    return app
