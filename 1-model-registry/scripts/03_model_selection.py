"""
scripts/03_model_selection.py
------------------------------
Selects the best model under a fixed budget constraint.

Constraint:  training time below a budget (--budget, in seconds)
Objective:   maximize cross-validated accuracy on the training split
             (the test split is only used to report the final result)
Rule:        among all models that satisfy the constraint,
             select the one with the highest accuracy.
             Tie-break by training time (faster wins).

Requires: scripts/02_train_and_register.py (registry/*.json must exist)
"""

import argparse
import os
from pathlib import Path

# Paths below are relative to this project's folder, wherever the script is run from
os.chdir(Path(__file__).resolve().parent.parent)
import json
import pandas as pd


# Load all models from the registry

registry_dir = "registry"
records = []

for fname in sorted(os.listdir(registry_dir)):
    if fname.endswith(".json") and fname != "selection_result.json":
        with open(os.path.join(registry_dir, fname)) as f:
            records.append(json.load(f))

df = pd.DataFrame([
    {
        "model_id":        r["model_id"],
        "algorithm":       r["algorithm"],
        "dataset_version": r["dataset_version"],
        "cv_accuracy":     r["metrics"]["cv_accuracy"],
        "accuracy":        r["metrics"]["accuracy"],
        "f1":              r["metrics"]["f1"],
        "train_time_s":    r["train_time_s"],
        "inf_time_s":      r["inference_time_s"],
    }
    for r in records
])

print("- All registered models -\n")
print(df.to_string(index=False))


# ── Define and apply budget constraint ────────────────────────────────────────

parser = argparse.ArgumentParser()
parser.add_argument("--budget", type=float, default=0.1,
                    help="maximum training time in seconds")
BUDGET_CONSTRAINT_S = parser.parse_args().budget

print(f"\n- Constraint: train_time < {BUDGET_CONSTRAINT_S}s -\n")

eligible = df[df["train_time_s"] < BUDGET_CONSTRAINT_S].copy()

if eligible.empty:
    print("No models satisfy the constraint. Consider increasing the budget.")
else:
    print(f"  {len(eligible)} eligible models:\n")
    print(eligible.to_string(index=False))

    # Select: highest CV accuracy, tie-break by training time
    best = eligible.sort_values(
        ["cv_accuracy", "train_time_s"], ascending=[False, True]
    ).iloc[0]

    print("\n- Selected model -\n")
    print(f"  Model ID:       {best['model_id']}")
    print(f"  Algorithm:      {best['algorithm']}")
    print(f"  Dataset:        v{best['dataset_version']}")
    print(f"  CV accuracy:    {best['cv_accuracy']}")
    print(f"  Test accuracy:  {best['accuracy']}")
    print(f"  F1-score:       {best['f1']}")
    print(f"  Train time:     {best['train_time_s']}s  (< {BUDGET_CONSTRAINT_S}s)")
    print(f"  Inference time: {best['inf_time_s']}s")

    # Save selection result
    result = {
        "constraint": {
            "metric":      "train_time_s",
            "operator":    "<",
            "threshold":   BUDGET_CONSTRAINT_S,
            "description": f"Training time must be below {BUDGET_CONSTRAINT_S} second(s)",
        },
        "selection_rule": (
            "Maximize cross-validated accuracy among eligible models. "
            "Tie-break by training time."
        ),
        "selected_model": best["model_id"],
        "selected_metrics": {
            "cv_accuracy":  best["cv_accuracy"],
            "accuracy":     best["accuracy"],
            "f1":           best["f1"],
            "train_time_s": best["train_time_s"],
            "inf_time_s":   best["inf_time_s"],
        },
        "n_eligible_models": len(eligible),
        "n_total_models":    len(df),
    }

    with open("registry/selection_result.json", "w") as f:
        json.dump(result, f, indent=2)

    print("\nResult saved to registry/selection_result.json")
