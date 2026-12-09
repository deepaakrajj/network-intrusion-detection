"""
Step 3: Semi-supervised anomaly detection baseline.
Train ONLY on normal (BENIGN) traffic, then test on unseen normal + attacks.
Run:  python baseline.py
Outputs: results_baseline.csv, recall_by_attack.csv, roc_curves.png
"""
import sys, time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.svm import OneClassSVM
from sklearn.metrics import (roc_auc_score, average_precision_score,
                             precision_score, recall_score, f1_score, roc_curve)

FILE = sys.argv[1] if len(sys.argv) > 1 else "wednesday_clean.csv"
SEED = 42
N_TRAIN = 20000      # normal flows used for training
N_TEST_EACH = 20000  # normal and attack flows in the test set (balanced)

df = pd.read_csv(FILE)
X_all = df.drop(columns=["Label", "is_attack"])
rng = np.random.RandomState(SEED)

# ---- Split: train on normal only; test on held-out normal + attacks ----
benign_idx = df.index[df["is_attack"] == 0].to_numpy().copy()
attack_idx = df.index[df["is_attack"] == 1].to_numpy()
rng.shuffle(benign_idx)
train_idx = benign_idx[:N_TRAIN]
test_benign = benign_idx[N_TRAIN:N_TRAIN + N_TEST_EACH]
# Sample attacks per type so every type is represented (keep all Heartbleed)
attacks = df.loc[attack_idx]
share = N_TEST_EACH / len(attacks)
test_attack = (attacks.groupby("Label", group_keys=False)
               .apply(lambda g: g.sample(max(len(g) if len(g) < 50 else int(len(g) * share), 1),
                                         random_state=SEED))).index.to_numpy()
test_idx = np.concatenate([test_benign, test_attack])

# ---- Preprocess: log-compress huge values, then standardize ----
def squash(X):
    X = X.to_numpy(dtype=float)
    return np.sign(X) * np.log1p(np.abs(X))

scaler = StandardScaler().fit(squash(X_all.loc[train_idx]))
X_train = scaler.transform(squash(X_all.loc[train_idx]))
X_test = scaler.transform(squash(X_all.loc[test_idx]))
y_test = df.loc[test_idx, "is_attack"].to_numpy()
labels_test = df.loc[test_idx, "Label"].to_numpy()
print(f"Train: {len(X_train):,} normal flows | Test: {int((y_test==0).sum()):,} normal + {int(y_test.sum()):,} attacks")

models = {
    "Isolation Forest": IsolationForest(n_estimators=200, random_state=SEED, n_jobs=-1),
    "Local Outlier Factor": LocalOutlierFactor(n_neighbors=20, novelty=True, n_jobs=-1),
    "One-Class SVM": OneClassSVM(kernel="rbf", gamma="scale", nu=0.05),
}

rows, per_attack, curves = [], {}, {}
for name, model in models.items():
    t = time.time()
    model.fit(X_train)
    # Higher score = more anomalous
    train_scores = -model.score_samples(X_train)
    test_scores = -model.score_samples(X_test)
    # Threshold: flag anything weirder than 95% of training normal traffic
    thr = np.percentile(train_scores, 95)
    pred = (test_scores > thr).astype(int)
    rows.append({
        "Model": name,
        "ROC-AUC": roc_auc_score(y_test, test_scores),
        "PR-AUC": average_precision_score(y_test, test_scores),
        "Precision": precision_score(y_test, pred),
        "Recall": recall_score(y_test, pred),
        "F1": f1_score(y_test, pred),
        "False alarm rate": pred[y_test == 0].mean(),
        "Seconds": time.time() - t,
    })
    per_attack[name] = pd.Series(pred[y_test == 1]).groupby(labels_test[y_test == 1]).mean()
    curves[name] = roc_curve(y_test, test_scores)[:2]
    print(f"  {name} done in {rows[-1]['Seconds']:.0f}s")

res = pd.DataFrame(rows).round(3)
by_attack = pd.DataFrame(per_attack).round(3)
by_attack.index.name = "Attack type (share detected)"
print("\n=== Overall results ===")
print(res.to_string(index=False))
print("\n=== Recall by attack type ===")
print(by_attack.to_string())
res.to_csv("results_baseline.csv", index=False)
by_attack.to_csv("recall_by_attack.csv")

plt.figure(figsize=(6, 5))
for name, (fpr, tpr) in curves.items():
    auc = res.loc[res.Model == name, "ROC-AUC"].iloc[0]
    plt.plot(fpr, tpr, label=f"{name} (AUC {auc:.3f})")
plt.plot([0, 1], [0, 1], "--", color="grey", lw=1)
plt.xlabel("False positive rate"); plt.ylabel("True positive rate (recall)")
plt.title("ROC curves: trained on normal traffic only")
plt.legend(loc="lower right"); plt.tight_layout()
plt.savefig("roc_curves.png", dpi=150)
print("\nSaved results_baseline.csv, recall_by_attack.csv, roc_curves.png")
