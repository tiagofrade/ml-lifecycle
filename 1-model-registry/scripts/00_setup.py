import os
from pathlib import Path

# Paths below are relative to this project's folder, wherever the script is run from
os.chdir(Path(__file__).resolve().parent.parent)
import json
import re
from datetime import datetime

import pandas as pd

"""
Reads the Titanic dataset in its ARFF format and converts it into CSV
"""


# read the ARFF file 

ARFF_PATH = "data/raw/titanic.arff"

#Parser ARFF to pandas DataFrame
def parse_arff(path):
    attributes = []
    data_lines = []
    in_data = False

    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("%"):
                continue
            if line.lower().startswith("@attribute"):
                parts = line.split(None, 2)
                attr_name = parts[1].strip("'")
                attributes.append(attr_name)
            elif line.lower().startswith("@data"):
                in_data = True
            elif in_data:
                data_lines.append(line)

    rows = []
    for line in data_lines:
        fields = re.split(r',(?=(?:[^"]*"[^"]*")*[^"]*$)', line)
        fields = [f.strip().strip('"').replace("?", "") for f in fields]
        rows.append(fields)

    df = pd.DataFrame(rows, columns=attributes)

    for col in ["pclass", "age", "sibsp", "parch", "fare", "body"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    df["survived"] = pd.to_numeric(df["survived"], errors="coerce").astype("Int64")
    df = df.replace("", float("nan"))

    return df


os.makedirs("data/raw", exist_ok=True)

print(f"reading {ARFF_PATH}...")
df = parse_arff(ARFF_PATH)

print(f"Dataset loaded: {df.shape[0]} rows, {df.shape[1]} columns")
print(f"Columns: {list(df.columns)}")
print(f"\nMissing values:")
print(df.isnull().sum().to_string())

raw_csv = "data/raw/titanic.csv"
df.to_csv(raw_csv, index=False)
print(f"\nStored in {raw_csv}")

meta = {
    "source": "Titanic ARFF (OpenML id=40945)",
    "original_file": ARFF_PATH,
    "created_at": datetime.now().isoformat(),
    "n_rows": int(df.shape[0]),
    "n_cols": int(df.shape[1]),
    "columns": list(df.columns),
    "target": "survived",
}

with open("data/raw/metadata.json", "w") as f:
    json.dump(meta, f, indent=2)

print("Metadata stored in data/raw/metadata.json")
