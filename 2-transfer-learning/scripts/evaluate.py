"""Aggregates registry/*.json over seeds and prints a Markdown comparison table."""

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
ORDER = ["scratch_run", "ft_full", "freeze_early", "freeze_mid", "frozen_linear", "ft_full_amp"]

records = [json.loads(p.read_text()) for p in sorted((ROOT / "registry").glob("*_s*.json"))]
if not records:
    raise SystemExit("No runs found. Run scripts/run_all.py first.")

runs = pd.DataFrame(records)
order = ORDER + sorted(set(runs["run_id"]) - set(ORDER))
table = runs.groupby("run_id").agg(
    seeds=("seed", "nunique"), acc=("accuracy", "mean"), std=("accuracy", "std"),
    train_s=("train_time_s", "mean"), latency=("inference_time_ms", "mean"),
    params=("trainable_params", "first"),
).reindex([r for r in order if r in set(runs["run_id"])])

print("| Run | Accuracy | Training time | Inference (100 images) | Trainable parameters | Seeds |")
print("|---|---|---|---|---|---|")
for run_id, r in table.iterrows():
    spread = f" ± {r['std'] * 100:.1f}" if r["seeds"] > 1 else ""
    print(f"| `{run_id}` | {r['acc'] * 100:.1f}%{spread} | {r['train_s']:.0f} s "
          f"| {r['latency']:.0f} ms | {int(r['params']):,} | {int(r['seeds'])} |")

if "ft_full" in table.index:
    full = table.loc["ft_full"]
    print("\nCompared with full fine-tuning:")
    for run_id, r in table.drop("ft_full").iterrows():
        print(f"- {run_id}: {(r['acc'] - full['acc']) * 100:+.1f} points of accuracy, "
              f"{full['train_s'] / r['train_s']:.2f}x training speed")
