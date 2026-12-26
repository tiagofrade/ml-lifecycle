from sklearn.datasets import fetch_20newsgroups
from sentence_transformers import SentenceTransformer
from pathlib import Path
import os
import sys
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.multiclass import OneVsRestClassifier
import torch
from torch import nn
from torch.utils.data import TensorDataset
from torch.utils.data import DataLoader
import json
import numpy as np


ROOT = Path(__file__).resolve().parent.parent
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))
from mlp import MLP

torch.manual_seed(42)

Path("models").mkdir(exist_ok=True)
Path("registry").mkdir(exist_ok=True)
Path("data").mkdir(exist_ok=True)


train_data = fetch_20newsgroups(
    subset="train",
    remove=("headers", "footers", "quotes")
)

test_data = fetch_20newsgroups(
    subset="test",
    remove=("headers", "footers", "quotes")
)

X_train_text = train_data.data
y_train = train_data.target

X_test_text = test_data.data
y_test = test_data.target

target_names = train_data.target_names


if Path("data/X_train_emb.npy").exists():
    print("Loading embeddings from cache...")
    X_train_emb = np.load("data/X_train_emb.npy")
    X_test_emb  = np.load("data/X_test_emb.npy")
else:
    print("Generating embeddings...")
    encoder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    X_train_emb = encoder.encode(X_train_text, batch_size=64, show_progress_bar=True)
    X_test_emb  = encoder.encode(X_test_text,  batch_size=64, show_progress_bar=True)
    np.save("data/X_train_emb.npy", X_train_emb)
    np.save("data/X_test_emb.npy",  X_test_emb)

with open("data/target_names.json", "w") as f:
    json.dump(list(target_names), f)

# LogisticRegression

logreg = LogisticRegression(
    max_iter=1000
)

logreg.fit(X_train_emb, y_train)

pred = logreg.predict(X_test_emb)

acc = accuracy_score(y_test, pred)

joblib.dump(
    logreg,
    "models/logreg.pkl"
)

print(f"logreg accuracy: {acc:.4f}")

#RandomForest

rf = RandomForestClassifier(
    n_estimators=200,
    n_jobs=-1,
    random_state=42
)

rf.fit(X_train_emb, y_train)

pred = rf.predict(X_test_emb)

acc_rf = accuracy_score(y_test, pred)

joblib.dump(
    rf,
    "models/rf.pkl"
)

print(f"rf accuracy: {acc_rf:.4f}")

#HistGradientBoosting

hgb = OneVsRestClassifier(
    HistGradientBoostingClassifier(
        random_state=42
    )
)

hgb.fit(X_train_emb, y_train)

pred = hgb.predict(X_test_emb)

acc_hgb = accuracy_score(y_test, pred)

joblib.dump(
    hgb,
    "models/hgb.pkl"
)

print(f"hgb accuracy: {acc_hgb:.4f}")

#MLP

X_train_tensor = torch.tensor(
    X_train_emb,
    dtype=torch.float32
)

y_train_tensor = torch.tensor(
    y_train,
    dtype=torch.long
)

train_loader = DataLoader(
    TensorDataset(
        X_train_tensor,
        y_train_tensor
    ),
    batch_size=128,
    shuffle=True
)

model = MLP()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=1e-3
)

criterion = nn.CrossEntropyLoss()

for epoch in range(5):

    model.train()

    for xb, yb in train_loader:

        optimizer.zero_grad()

        logits = model(xb)

        loss = criterion(logits, yb)

        loss.backward()

        optimizer.step()


model.eval()

with torch.no_grad():

    X_test_tensor = torch.tensor(
        X_test_emb,
        dtype=torch.float32
    )

    logits = model(X_test_tensor)

    pred = logits.argmax(1).numpy()

acc_mlp = accuracy_score(
    y_test,
    pred
)

torch.save(
    model.state_dict(),
    "models/mlp.pt"
)

print(f"mlp accuracy: {acc_mlp:.4f}")

def save_registry(
    model_id,
    algorithm,
    accuracy,
    model_path
):

    data = {
        "model_id": model_id,
        "algorithm": algorithm,
        "accuracy": float(accuracy),
        "model_path": model_path
    }

    with open(
        f"registry/{model_id}.json",
        "w"
    ) as f:
        json.dump(
            data,
            f,
            indent=2
        )


save_registry(
    "logreg",
    "LogisticRegression",
    acc,
    "models/logreg.pkl"
)

save_registry(
    "rf",
    "RandomForest",
    acc_rf,
    "models/rf.pkl"
)

save_registry(
    "hgb",
    "HistGradientBoosting",
    acc_hgb,
    "models/hgb.pkl"
)

save_registry(
    "mlp",
    "PyTorchMLP",
    acc_mlp,
    "models/mlp.pt"
)
