"""Plots results/sweep.json to results/latency.png and prints a Markdown table."""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
LABELS = {
    "baseline": ("Baseline", "#6b7280", "o"),
    "batching": ("+ batching, prediction cache", "#d97706", "s"),
    "sharing": ("+ embedding sharing", "#2563eb", "^"),
}

rows = json.loads((ROOT / "results" / "sweep.json").read_text())
repeat_rates = sorted({r["repeat_rate"] for r in rows})

fig, axes = plt.subplots(2, len(repeat_rates), figsize=(4.6 * len(repeat_rates), 7),
                         sharex=True, sharey="row", squeeze=False)
for col, repeat_rate in enumerate(repeat_rates):
    for row, (metric, name) in enumerate([("mean_ms", "Mean"), ("p95_ms", "p95")]):
        ax = axes[row][col]
        for mode, (label, color, marker) in LABELS.items():
            points = sorted((r["rps"], r[metric]) for r in rows
                            if r["mode"] == mode and r["repeat_rate"] == repeat_rate
                            and r[metric] is not None)
            if points:
                ax.plot(*zip(*points), marker=marker, color=color, label=label)
        ax.set_yscale("log")
        ax.grid(alpha=0.3)
        ax.spines[["top", "right"]].set_visible(False)
        if row == 0:
            ax.set_title(f"{repeat_rate:.0%} repeated texts")
        else:
            ax.set_xlabel("Requests per second")
        if col == 0:
            ax.set_ylabel(f"{name} latency (ms, log)")
handles, labels = axes[0][0].get_legend_handles_labels()
fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False)
fig.tight_layout(rect=(0, 0, 1, 0.95))
fig.savefig(ROOT / "results" / "latency.png", dpi=150)

print("| Repeated | RPS | Configuration | Mean (ms) | p95 (ms) | Texts encoded / requests |")
print("|---|---|---|---|---|---|")
for r in sorted(rows, key=lambda r: (r["repeat_rate"], r["rps"], list(LABELS).index(r["mode"]))):
    if r["mean_ms"] is not None:
        print(f"| {r['repeat_rate']:.0%} | {r['rps']:g} | {r['mode']} | {r['mean_ms']:.0f} "
              f"| {r['p95_ms']:.0f} | {r['server']['texts_encoded']} / {r['requests']} |")
print("\nSaved results/latency.png")
