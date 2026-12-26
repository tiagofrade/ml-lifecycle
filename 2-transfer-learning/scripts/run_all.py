"""Trains every configuration once per seed, skipping runs that are already registered."""

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EARLY = ["conv1", "bn1", "layer1"]
MID = EARLY + ["layer2", "layer3"]
RUNS = {
    "scratch_run": ["--init", "scratch"],
    "ft_full": [],
    "freeze_early": ["--freeze", *EARLY],
    "freeze_mid": ["--freeze", *MID],
    "frozen_linear": ["--freeze", *MID, "layer4"],
    "ft_full_amp": ["--amp"],
}

parser = argparse.ArgumentParser()
parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
parser.add_argument("--epochs", type=int, default=5)
args = parser.parse_args()

for seed in args.seeds:
    for run_id, options in RUNS.items():
        if (ROOT / "registry" / f"{run_id}_s{seed}.json").exists():
            print(f"{run_id} (seed {seed}): already done")
            continue
        print(f"\n=== {run_id} (seed {seed})")
        subprocess.run(
            [sys.executable, str(ROOT / "scripts" / "train.py"), "--run_id", run_id,
             "--seed", str(seed), "--epochs", str(args.epochs), *options],
            check=True,
        )
