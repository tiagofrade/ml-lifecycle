"""

scripts/02_train_and_register.py
---------------------------------
Trains 12 models on the Titanic dataset (multiple versions and algorithms)
and registers each one with complete metadata in registry/model_*.json.

Models:
  M01-M03  Logistic Regression       (ds_v1, ds_v2, ds_v3)
  M04-M05  Decision Tree             (ds_v2, different max_depth)
  M06-M07  Random Forest             (ds_v2, ds_v3)
  M08-M09  Gradient Boosting         (ds_v2, ds_v3)
  M10      SVM                       (ds_v2)
  M11      K-Nearest Neighbours      (ds_v2)
  M12      Logistic Regression       (ds_v2, C=0.01 -- hyperparameter tuning)

Requires: scripts/01_dataset_versioning.py

"""

import os
from pathlib import Path

# Paths below are relative to this project's folder, wherever the script is run from
os.chdir(Path(__file__).resolve().parent.parent)
import json
import time
from datetime import datetime

import numpy as np
import pandas as pd
import joblib

from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import cross_val_score
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline


os.makedirs("models", exist_ok=True)
os.makedirs("registry", exist_ok=True)


# Helpers 

def load_dataset(version_id):
    """Load train and test splits for a given dataset version."""
    folder = f"data/ds_v{version_id}"
    train = pd.read_csv(f"{folder}/train.csv")
    test  = pd.read_csv(f"{folder}/test.csv")
    X_train = train.drop("survived", axis=1)
    y_train = train["survived"]
    X_test  = test.drop("survived", axis=1)
    y_test  = test["survived"]
    return X_train, y_train, X_test, y_test


def measure_inference_time(model, X_test, n_runs=10, batch_size=100):
    """Average inference time over 10 runs on a batch of 100 samples."""
    X_batch = X_test.sample(
        n=min(batch_size, len(X_test)), random_state=42
    )
    times = []
    for _ in range(n_runs):
        t0 = time.perf_counter()
        model.predict(X_batch)
        times.append(time.perf_counter() - t0)
    return round(float(np.mean(times)), 6)


def register_model(model_id, model, algorithm, hyperparams, dataset_version,
                   X_train, y_train, X_test, y_test,
                   train_time, lineage=None):
    """Evaluate, serialize, and register a model with full metadata."""

    # Evaluation
    y_pred = model.predict(X_test)
    metrics = {
        "accuracy":  round(accuracy_score(y_test, y_pred), 4),
        "precision": round(precision_score(y_test, y_pred, zero_division=0), 4),
        "recall":    round(recall_score(y_test, y_pred, zero_division=0), 4),
        "f1":        round(f1_score(y_test, y_pred, zero_division=0), 4),
    }

    # 5-fold CV on the training split: used for model selection, so the test
    # split is only ever used for reporting
    cv = cross_val_score(clone(model), X_train, y_train, cv=5, scoring="accuracy")
    metrics["cv_accuracy"] = round(float(cv.mean()), 4)

    # Inference time
    inf_time = measure_inference_time(model, X_test)

    # Serialize model
    model_path = f"models/{model_id}.joblib"
    joblib.dump(model, model_path)

    # Metadata
    record = {
        "model_id":        model_id,
        "algorithm":       algorithm,
        "hyperparameters": hyperparams,
        "dataset_version": dataset_version,
        "model_path":      model_path,
        "metrics":         metrics,
        "train_time_s":    round(train_time, 4),
        "inference_time_s": inf_time,
        "created_at":      datetime.now().isoformat(),
        "lineage":         lineage or {},
    }

    registry_path = f"registry/{model_id}.json"
    with open(registry_path, "w") as f:
        json.dump(record, f, indent=2)

    print(f"  {model_id} | acc={metrics['accuracy']} | "
          f"train={train_time:.3f}s | inf={inf_time:.4f}s | ds=v{dataset_version}")

    return record


def train_and_register(model_id, estimator, algorithm, hyperparams,
                       dataset_version, lineage=None, scale=False):
    X_train, y_train, X_test, y_test = load_dataset(dataset_version)

    if scale:
        pipeline = Pipeline([("scaler", StandardScaler()), ("model", estimator)])
        t0 = time.perf_counter()
        pipeline.fit(X_train, y_train)
        train_time = time.perf_counter() - t0
        return register_model(
            model_id, pipeline, algorithm, hyperparams,
            dataset_version, X_train, y_train, X_test, y_test,
            train_time, lineage,
        )
    else:
        t0 = time.perf_counter()
        estimator.fit(X_train, y_train)
        train_time = time.perf_counter() - t0
        return register_model(
            model_id, estimator, algorithm, hyperparams,
            dataset_version, X_train, y_train, X_test, y_test,
            train_time, lineage,
        )


# MODELS

print("\n- Registering models -\n")

records = []

# M01 - Logistic Regression, ds_v1 (numeric baseline)
records.append(train_and_register(
    model_id="model_M01",
    estimator=LogisticRegression(C=1.0, max_iter=1000, random_state=42),
    algorithm="LogisticRegression",
    hyperparams={"C": 1.0, "max_iter": 1000},
    dataset_version=1,
    scale=True,
    lineage={
        "parent_models": [],
        "relation": "root -- numeric baseline",
    },
))

# M02 - Logistic Regression, ds_v2 (with categorical features)
# Lineage: same algorithm as M01, retrained on a richer dataset
records.append(train_and_register(
    model_id="model_M02",
    estimator=LogisticRegression(C=1.0, max_iter=1000, random_state=42),
    algorithm="LogisticRegression",
    hyperparams={"C": 1.0, "max_iter": 1000},
    dataset_version=2,
    scale=True,
    lineage={
        "parent_models": ["model_M01"],
        "relation": "retrained_on_different_dataset -- adds categorical features (sex, embarked)",
    },
))

# M03 - Logistic Regression, ds_v3 (feature engineering)
# Lineage: same algorithm as M02, retrained on dataset with engineered features
records.append(train_and_register(
    model_id="model_M03",
    estimator=LogisticRegression(C=1.0, max_iter=1000, random_state=42),
    algorithm="LogisticRegression",
    hyperparams={"C": 1.0, "max_iter": 1000},
    dataset_version=3,
    scale=True,
    lineage={
        "parent_models": ["model_M02"],
        "relation": "retrained_on_different_dataset -- feature engineering (family_size, is_alone, title)",
    },
))

# M04 - Decision Tree, ds_v2, max_depth=3 (shallow, low overfitting risk)
records.append(train_and_register(
    model_id="model_M04",
    estimator=DecisionTreeClassifier(max_depth=3, random_state=42),
    algorithm="DecisionTree",
    hyperparams={"max_depth": 3},
    dataset_version=2,
    lineage={
        "parent_models": [],
        "relation": "root -- shallow Decision Tree (low overfitting risk)",
    },
))

# M05 - Decision Tree, ds_v2, max_depth=10
# Lineage: hyperparameter tuning of M04
records.append(train_and_register(
    model_id="model_M05",
    estimator=DecisionTreeClassifier(max_depth=10, random_state=42),
    algorithm="DecisionTree",
    hyperparams={"max_depth": 10},
    dataset_version=2,
    lineage={
        "parent_models": ["model_M04"],
        "relation": "hyperparameter_tuning -- max_depth increased from 3 to 10",
    },
))

# M06 - Random Forest, ds_v2
# Lineage: algorithm upgrade from Decision Tree (M04, M05) to ensemble
records.append(train_and_register(
    model_id="model_M06",
    estimator=RandomForestClassifier(n_estimators=100, random_state=42),
    algorithm="RandomForest",
    hyperparams={"n_estimators": 100, "max_depth": None},
    dataset_version=2,
    lineage={
        "parent_models": ["model_M04", "model_M05"],
        "relation": "algorithm_upgrade -- ensemble of Decision Trees",
    },
))

# M07 - Random Forest, ds_v3 (feature engineering)
# Lineage: same algorithm as M06, retrained on ds_v3
records.append(train_and_register(
    model_id="model_M07",
    estimator=RandomForestClassifier(n_estimators=100, random_state=42),
    algorithm="RandomForest",
    hyperparams={"n_estimators": 100, "max_depth": None},
    dataset_version=3,
    lineage={
        "parent_models": ["model_M06"],
        "relation": "retrained_on_different_dataset -- feature engineering in ds_v3",
    },
))

# M08 - Gradient Boosting, ds_v2 (default hyperparameters)
records.append(train_and_register(
    model_id="model_M08",
    estimator=GradientBoostingClassifier(n_estimators=100, learning_rate=0.1,
                                          random_state=42),
    algorithm="GradientBoosting",
    hyperparams={"n_estimators": 100, "learning_rate": 0.1},
    dataset_version=2,
    lineage={
        "parent_models": [],
        "relation": "root -- Gradient Boosting with default hyperparameters",
    },
))

# M09 - Gradient Boosting, ds_v3
# Lineage: same algorithm as M08, retrained on ds_v3
records.append(train_and_register(
    model_id="model_M09",
    estimator=GradientBoostingClassifier(n_estimators=100, learning_rate=0.1,
                                          random_state=42),
    algorithm="GradientBoosting",
    hyperparams={"n_estimators": 100, "learning_rate": 0.1},
    dataset_version=3,
    lineage={
        "parent_models": ["model_M08"],
        "relation": "retrained_on_different_dataset -- feature engineering in ds_v3",
    },
))

# M10 - SVM with RBF kernel, ds_v2
records.append(train_and_register(
    model_id="model_M10",
    estimator=SVC(C=1.0, kernel="rbf", random_state=42),
    algorithm="SVM",
    hyperparams={"C": 1.0, "kernel": "rbf"},
    dataset_version=2,
    scale=True,
    lineage={
        "parent_models": [],
        "relation": "root -- SVM with RBF kernel",
    },
))

# M11 - KNN, ds_v2, k=5
records.append(train_and_register(
    model_id="model_M11",
    estimator=KNeighborsClassifier(n_neighbors=5),
    algorithm="KNN",
    hyperparams={"n_neighbors": 5},
    dataset_version=2,
    scale=True,
    lineage={
        "parent_models": [],
        "relation": "root -- KNN k=5",
    },
))

# M12 - Logistic Regression, ds_v2, C=0.01 (strong regularization)
# Lineage: hyperparameter tuning of M02
records.append(train_and_register(
    model_id="model_M12",
    estimator=LogisticRegression(C=0.01, max_iter=1000, random_state=42),
    algorithm="LogisticRegression",
    hyperparams={"C": 0.01, "max_iter": 1000},
    dataset_version=2,
    scale=True,
    lineage={
        "parent_models": ["model_M02"],
        "relation": "hyperparameter_tuning -- C reduced from 1.0 to 0.01 (stronger regularization)",
    },
))



print("\n- Summary -\n")
summary = pd.DataFrame([
    {
        "model_id":   r["model_id"],
        "algorithm":  r["algorithm"],
        "ds_version": r["dataset_version"],
        "cv_acc":     r["metrics"]["cv_accuracy"],
        "test_acc":   r["metrics"]["accuracy"],
        "f1":         r["metrics"]["f1"],
        "train_s":    r["train_time_s"],
        "inf_s":      r["inference_time_s"],
    }
    for r in records
])
print(summary.to_string(index=False))
print(f"\n{len(records)} models registered.")
