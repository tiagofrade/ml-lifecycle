"""
scripts/01_dataset_versioning.py
---------------------------------
Creates 3 versions of the titanic dataset each with different preprocessing
Each version is stored in data/ds_v{N}/

Dependent on: scripts/00_setup.py (data/raw/titanic.csv should exist)
"""

import os
from pathlib import Path

# Paths below are relative to this project's folder, wherever the script is run from
os.chdir(Path(__file__).resolve().parent.parent)
import json
import re
from datetime import datetime

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split


# Helpers

"""Saves train.csv, test.csv and metadata.json for a version"""
def save_version(version_id, train_df, test_df, meta):
    folder = f"data/ds_v{version_id}"
    os.makedirs(folder, exist_ok=True)

    train_df.to_csv(f"{folder}/train.csv", index=False)
    test_df.to_csv(f"{folder}/test.csv", index=False)

    meta["version_id"] = version_id
    meta["source_dataset"] = "data/raw/titanic.csv"
    meta["created_at"] = datetime.now().isoformat()
    meta["n_train"] = len(train_df)
    meta["n_test"] = len(test_df)
    meta["features"] = [c for c in train_df.columns if c != "survived"]
    meta["target"] = "survived"

    with open(f"{folder}/metadata.json", "w") as f:
        json.dump(meta, f, indent=2)

    print(f"Version {version_id} stored in {folder}/")
    print(f"Train: {len(train_df)} lines | Test: {len(test_df)} lines")
    print(f"Features: {meta['features']}\n")


def split(df):
    """Same rows in train/test for every version, so models stay comparable."""
    return train_test_split(df, test_size=0.2, random_state=42)


def fill_missing(train_df, test_df, medians=(), modes=()):
    """Learn fill values on the training split only, then apply them to both."""
    values = {c: train_df[c].median() for c in medians}
    values.update({c: train_df[c].mode()[0] for c in modes})
    return train_df.fillna(values), test_df.fillna(values)


# Load raw
df_raw = pd.read_csv("data/raw/titanic.csv")
df_raw["survived"] = df_raw["survived"].astype(int)

# names to lower
df_raw.columns = [c.lower() for c in df_raw.columns]

print(f"Dataset raw loaded: {df_raw.shape}")
print(f"Missing values:\n{df_raw.isnull().sum()}\n")


# VERSION 1 - NUMERIC
# 
# For this version i wanted to the simplest one first, so i decided to just 
# include numeric features
# Missing values -> median (median because its stronger against outliers)
# Split: 80/20 with random_state=42


df_v1 = df_raw.copy()

numeric_cols = ["pclass", "age", "sibsp", "parch", "fare"]
df_v1 = df_v1[numeric_cols + ["survived"]]

train_v1, test_v1 = split(df_v1)
train_v1, test_v1 = fill_missing(train_v1, test_v1, medians=numeric_cols)

save_version(
    version_id=1,
    train_df=train_v1,
    test_df=test_v1,
    meta={
        "description": "Numeric Baseline - only numeric features",
        "preprocessing_steps": [
            "Numeric Columns: pclass, age, sibsp, parch, fare",
            "Missing values filled with the training-split median",
            "Train/test split 80/20 with random_state=42",
        ],
        "split": {"test_size": 0.2, "random_state": 42},
        "missing_strategy": "median",
    },
)


# VERSION 2 — CATEGORICAL ENCODING
#
# In this version, i added categorical information (sex, embarked) that has a strong
# predictive value. One-Hot Encoding for embarked, and label encoding for sex
# Missing age -> median; missing embarked -> mode
# Split: 80/20 with random_state=42


df_v2 = df_raw.copy()

# Columns
cols_v2 = ["pclass", "age", "sibsp", "parch", "fare", "sex", "embarked"]
df_v2 = df_v2[cols_v2 + ["survived"]]

# Fixed categories: both splits get the same one-hot columns
df_v2["sex"] = (df_v2["sex"] == "female").astype(int)  # 1=female, 0=male
train_v2, test_v2 = split(df_v2)
train_v2, test_v2 = fill_missing(
    train_v2, test_v2, medians=["age", "fare"], modes=["embarked"]
)


def encode_embarked(df):
    port = pd.Categorical(df["embarked"], categories=["C", "Q", "S"])
    dummies = pd.get_dummies(port, prefix="embarked", drop_first=True)
    dummies.index = df.index
    return pd.concat([df.drop("embarked", axis=1), dummies], axis=1)


train_v2, test_v2 = encode_embarked(train_v2), encode_embarked(test_v2)

save_version(
    version_id=2,
    train_df=train_v2,
    test_df=test_v2,
    meta={
        "description": "Numeric + categorical — adds sex and embarked with encoding",
        "preprocessing_steps": [
            "Columns: pclass, age, sibsp, parch, fare, sex, embarked",
            "Missing age and fare → training-split median",
            "Missing embarked → training-split mode",
            "sex: Binary Label Encoding (1=female, 0=male)",
            "embarked: One-Hot Encoding with drop_first=True",
            "Train/test split 80/20 with random_state=42",
        ],
        "split": {"test_size": 0.2, "random_state": 42},
        "missing_strategy": {"age": "median", "fare": "median", "embarked": "mode"},
        "encoding": {"sex": "label", "embarked": "one-hot"},
    },
)


# VERSION 3 — Feature engineering
#
# I made new features that capture implicit info on the dataset
# - family_size = sibsp + parch + 1 (total size of the family)
# - is_alone = 1 if family_size == 1 (travelled alone)
# - title = title extracted from the name (Mr, Mrs, Miss, Master, Other)
#   titles can indicate age, sex, social status

df_v3 = df_raw.copy()

# Feature engineering
df_v3["family_size"] = df_v3["sibsp"] + df_v3["parch"] + 1
df_v3["is_alone"] = (df_v3["family_size"] == 1).astype(int)

# Names look like "Surname, Title. Given names"
def extract_title(name):
    if not isinstance(name, str):
        return "Other"
    match = re.search(r",\s*([A-Za-z]+)\.", name)
    title = match.group(1) if match else ""
    return title if title in ("Mr", "Mrs", "Miss", "Master") else "Other"

df_v3["title"] = df_v3["name"].apply(extract_title)

# Title Encoding
title_dummies = pd.get_dummies(df_v3["title"], prefix="title", drop_first=True)

# Sex encoding
df_v3["sex"] = (df_v3["sex"] == "female").astype(int)

# final features
feat_cols_v3 = ["pclass", "sex", "age", "fare", "family_size", "is_alone"]
df_v3 = pd.concat([df_v3[feat_cols_v3 + ["survived"]], title_dummies], axis=1)

train_v3, test_v3 = split(df_v3)
train_v3, test_v3 = fill_missing(train_v3, test_v3, medians=["age", "fare"])

save_version(
    version_id=3,
    train_df=train_v3,
    test_df=test_v3,
    meta={
        "description": "Feature engineering — family_size, is_alone, title",
        "preprocessing_steps": [
            "family_size = sibsp + parch + 1",
            "is_alone = 1 if family_size == 1",
            "title: extracted from the name (Mr, Mrs, Miss, Master, Other) with One-Hot Encoding",
            "sex: Binary Label Encoding (1=female, 0=male)",
            "Missing age and fare → training-split median",
            "Train/test split 80/20 with random_state=42",
        ],
        "split": {"test_size": 0.2, "random_state": 42},
        "missing_strategy": {"age": "median", "fare": "median"},
        "engineered_features": ["family_size", "is_alone", "title"],
    },
)

print("Dataset versioning — 3 versions.")
