"""
Step 1: Load and explore the CICIDS2017 Wednesday data.
Run from your project folder with the venv active:
    python explore.py
"""
import numpy as np
import pandas as pd

FILE = "Wednesday-workingHours.pcap_ISCX.csv"

# 1. Load the data
df = pd.read_csv(FILE, low_memory=False)

# Column names in this dataset start with a space (" Label"), so clean them
df.columns = df.columns.str.strip()

print("=== Size ===")
print(f"Rows: {len(df):,}   Columns: {df.shape[1]}")

# 2. What kinds of traffic are in here?
print("\n=== Traffic types (Label) ===")
counts = df["Label"].value_counts()
print(counts.to_string())
attack_share = (df["Label"] != "BENIGN").mean() * 100
print(f"\nAttack traffic: {attack_share:.1f}% of all rows")

# 3. Data quality checks
numeric = df.select_dtypes(include=[np.number])
print("\n=== Data quality ===")
print(f"Missing values (NaN): {int(df.isna().sum().sum()):,}")
print(f"Infinite values:      {int(np.isinf(numeric).sum().sum()):,}")
print(f"Duplicate rows:       {int(df.duplicated().sum()):,}")
constant_cols = [c for c in numeric.columns if numeric[c].nunique() <= 1]
print(f"Columns with one constant value (useless): {len(constant_cols)}")
if constant_cols:
    print("  " + ", ".join(constant_cols))

# 4. Which columns have the bad values?
bad = pd.DataFrame({
    "NaN": df.isna().sum(),
    "Inf": np.isinf(numeric).sum(),
}).fillna(0).astype(int)
bad = bad[(bad["NaN"] > 0) | (bad["Inf"] > 0)]
if not bad.empty:
    print("\n=== Columns with NaN or Inf ===")
    print(bad.to_string())

print("\nDone. Paste this whole output back to Claude.")
