"""
Latency benchmark: open-loop Poisson arrivals, swept over request rate and repeat rate.

Starts the server once per configuration, clears its caches before every run and writes
results/sweep.json. Then run scripts/plot_results.py.

  python scripts/benchmark.py                       # full sweep
  python scripts/benchmark.py --rps 5 20 --duration 10
"""

import argparse
import asyncio
import json
import os
import random
import subprocess
import sys
import time
from pathlib import Path

import aiohttp
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
MODES = ["baseline", "batching", "sharing"]
MODEL_IDS = ["logreg", "rf", "hgb", "mlp"]
HOT_POOL_SIZE = 20
SEED = 42


def load_texts():
    from sklearn.datasets import fetch_20newsgroups

    data = fetch_20newsgroups(subset="test", remove=("headers", "footers", "quotes")).data
    return list(dict.fromkeys(t for t in data if t.strip()))  # no empty or duplicate texts


def build_workload(texts, rps, duration, repeat_rate, seed=SEED):
    """List of (arrival time, payload). Outside the hot pool, no text is ever used twice."""
    rng = random.Random(seed)
    shuffled = rng.sample(texts, len(texts))
    hot, unique = shuffled[:HOT_POOL_SIZE], iter(shuffled[HOT_POOL_SIZE:])
    workload, t = [], rng.expovariate(rps)
    while t < duration:
        text = rng.choice(hot) if rng.random() < repeat_rate else next(unique, None)
        if text is None:
            raise ValueError("Not enough unique texts: lower --rps or --duration")
        workload.append((t, {"text": text, "model_id": rng.choice(MODEL_IDS)}))
        t += rng.expovariate(rps)
    return workload


async def run_load(session, url, workload):
    latencies, errors = [], 0
    start = time.perf_counter()

    async def send(at, payload):
        nonlocal errors
        await asyncio.sleep(max(0, start + at - time.perf_counter()))
        try:
            async with session.post(f"{url}/predict", json=payload) as response:
                await response.read()
                response.raise_for_status()
        except (aiohttp.ClientError, asyncio.TimeoutError):
            errors += 1
            return
        # Measured from the scheduled arrival, so client-side delays count too
        latencies.append((time.perf_counter() - start - at) * 1000)

    await asyncio.gather(*(send(at, payload) for at, payload in workload))
    return latencies, errors, time.perf_counter() - start


async def wait_until_ready(session, url, process, timeout=300):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if process.poll() is not None:
            raise RuntimeError("The server stopped while starting, see its output above")
        try:
            async with session.get(f"{url}/metrics") as response:
                if response.status == 200:
                    return
        except aiohttp.ClientError:
            pass
        await asyncio.sleep(0.5)
    raise RuntimeError("The server did not start in time")


async def main(args):
    texts = load_texts()
    url = f"http://127.0.0.1:{args.port}"
    results = []
    # No connection limit: the client must never be the one holding requests back
    connector = aiohttp.TCPConnector(limit=0)
    timeout = aiohttp.ClientTimeout(total=600)
    async with aiohttp.ClientSession(connector=connector, timeout=timeout) as session:
        for mode in args.modes:
            process = subprocess.Popen(
                [sys.executable, "-m", "uvicorn", args.app, "--factory",
                 "--port", str(args.port), "--log-level", "warning"],
                cwd=ROOT, env={**os.environ, "SERVING_MODE": mode},
            )
            try:
                await wait_until_ready(session, url, process)
                warmup = [(0.1 * i, {"text": f"warm-up {i}", "model_id": MODEL_IDS[i % 4]})
                          for i in range(12)]
                await run_load(session, url, warmup)
                for repeat_rate in args.repeat_rates:
                    for rps in args.rps:
                        (await session.post(f"{url}/reset")).release()
                        workload = build_workload(texts, rps, args.duration, repeat_rate)
                        latencies, errors, elapsed = await run_load(session, url, workload)
                        async with session.get(f"{url}/metrics") as response:
                            metrics = await response.json()
                        row = {
                            "mode": mode, "repeat_rate": repeat_rate, "rps": rps,
                            "requests": len(workload), "errors": errors,
                            "mean_ms": float(np.mean(latencies)) if latencies else None,
                            "p95_ms": float(np.percentile(latencies, 95)) if latencies else None,
                            "throughput": len(latencies) / elapsed,
                            "server": metrics,
                        }
                        results.append(row)
                        print(f"{mode:<9} repeat={repeat_rate:>4.0%} rps={rps:>4g}  "
                              f"mean={row['mean_ms'] or 0:>8.1f}ms  p95={row['p95_ms'] or 0:>8.1f}ms  "
                              f"errors={errors}")
            finally:
                process.terminate()
                process.wait()
    output = ROOT / "results" / "sweep.json"
    output.parent.mkdir(exist_ok=True)
    output.write_text(json.dumps(results, indent=2))
    print(f"\nSaved {output.relative_to(ROOT)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--rps", type=float, nargs="+", default=[1, 5, 10, 20, 30])
    parser.add_argument("--repeat-rates", type=float, nargs="+", default=[0.0, 0.1, 0.2])
    parser.add_argument("--modes", nargs="+", choices=MODES, default=MODES)
    parser.add_argument("--duration", type=float, default=30, help="seconds per run")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--app", default="server:create_app", help=argparse.SUPPRESS)
    asyncio.run(main(parser.parse_args()))
