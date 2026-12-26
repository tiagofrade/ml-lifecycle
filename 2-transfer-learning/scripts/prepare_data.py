"""
Downloads CIFAR-10 via torchvision and creates a reproducible subset.

Subset:
- 10,000 training samples
- 2,000 test samples
- Deterministic via fixed seed

Resolution:
- CIFAR-10 (32x32) upsampled to 224x224 for ResNet compatibility

Output:
- data/raw/ (dataset)
- data/subset.json (indices + metadata)

"""

from pathlib import Path
import json
import random
from datetime import datetime
from collections import Counter

import torch
import torchvision
import torchvision.transforms as transforms


# Project root resolution
# This ensures paths are ALWAYS relative to the project root,
# regardless of where the script is executed from.

ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = ROOT / "data" / "raw"
SUBSET_PATH = ROOT / "data" / "subset.json"

DATA_DIR.mkdir(parents=True, exist_ok=True)
SUBSET_PATH.parent.mkdir(parents=True, exist_ok=True)


# Config

SEED = 42
N_TRAIN = 10_000
N_TEST = 2_000
INPUT_RES = 224

CIFAR10_CLASSES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck"
]


# Reproducibility

random.seed(SEED)
torch.manual_seed(SEED)


# Transforms

transform = transforms.Compose([
    transforms.Resize((INPUT_RES, INPUT_RES)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    ),
])


# Download dataset 

print("Downloading CIFAR-10...")

full_train = torchvision.datasets.CIFAR10(
    root=str(DATA_DIR), train=True, download=True, transform=transform
)

full_test = torchvision.datasets.CIFAR10(
    root=str(DATA_DIR), train=False, download=True, transform=transform
)

print(f"Full train: {len(full_train)}")
print(f"Full test : {len(full_test)}")


# Create reproducible subset

train_indices = sorted(random.sample(range(len(full_train)), N_TRAIN))
test_indices = sorted(random.sample(range(len(full_test)), N_TEST))

print("\nSubset created:")
print(f"Train subset: {len(train_indices)}")
print(f"Test subset : {len(test_indices)}")


# Class distribution check

train_labels = [full_train.targets[i] for i in train_indices]
test_labels = [full_test.targets[i] for i in test_indices]

train_dist = Counter(train_labels)
test_dist = Counter(test_labels)

print("\nClass distribution:")
for i, cls in enumerate(CIFAR10_CLASSES):
    print(f"{cls:<12} train={train_dist[i]:>5} test={test_dist[i]:>5}")


# Save subset metadata

subset_meta = {
    "seed": SEED,
    "n_train": N_TRAIN,
    "n_test": N_TEST,
    "input_res": INPUT_RES,
    "train_indices": train_indices,
    "test_indices": test_indices,
    "classes": CIFAR10_CLASSES,
    "normalization": {
        "mean": [0.485, 0.456, 0.406],
        "std": [0.229, 0.224, 0.225],
        "note": "ImageNet normalization used for comparability"
    },
    "resolution_note": "Upsampled from 32x32 to 224x224 for ResNet compatibility",
    "created_at": datetime.now().isoformat(),
}

with open(SUBSET_PATH, "w") as f:
    json.dump(subset_meta, f, indent=2)

print(f"\nSaved subset to: {SUBSET_PATH}")
print("Done.")
