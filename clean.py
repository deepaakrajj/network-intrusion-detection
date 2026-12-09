"""
Step 2: Clean the CICIDS2017 Wednesday data and save a clean copy.
Run from your project folder with the venv active:
    python clean.py
Output: wednesday_clean.parquet (fast to load in later steps)
"""
import sys
import numpy as np
import pandas as pd

FILE = sys.argv[1] if len(sys.argv) > 1 else "Wednesday-workingHours.pcap_ISCX.csv"
OUT = sys.argv[2] if len(sys.argv) > 2 else "wednesday_clean.csv"

df = pd.read_csv(FILE, low_memory=False)
df.columns = df.columns.str.strip()
start = len(df)

# 1. Turn infinities into missing values, then drop rows with any missing value
df = df.replace([np.inf, -np.inf], np.nan)
before = len(df)
df = df.dropna()
print(f"Dropped {before - len(df):,} rows with NaN/Inf")

# 2. Drop exact duplicate rows
before = len(df)
df = df.drop_duplicates()
print(f"Dropped {before - len(df):,} duplicate rows")

# 3. Drop columns that never change (they carry no information)
features = df.drop(columns=["Label"])
constant = [c for c in features.columns if features[c].nunique() <= 1]
df = df.drop(columns=constant)
print(f"Dropped {len(constant)} constant columns")

# 4. Drop columns that are exact copies of another column
features = df.drop(columns=["Label"])
seen, dupe_cols = {}, []
for c in features.columns:
    key = pd.util.hash_pandas_object(features[c], index=False).sum()
    if key in seen and features[c].equals(features[seen[key]]):
        dupe_cols.append(c)
    else:
        seen.setdefault(key, c)
df = df.drop(columns=dupe_cols)
print(f"Dropped {len(dupe_cols)} duplicated columns: {dupe_cols}")

# 5. Add a simple 0/1 target: 0 = normal, 1 = attack
df["is_attack"] = (df["Label"] != "BENIGN").astype(int)

print(f"\nRows: {start:,} -> {len(df):,}")
print(f"Feature columns left: {df.shape[1] - 2}")
print("\nLabels after cleaning:")
print(df["Label"].value_counts().to_string())
print(f"\nAttack share: {df['is_attack'].mean()*100:.1f}%")

df.to_csv(OUT, index=False)
print(f"\nSaved clean data to {OUT}")
