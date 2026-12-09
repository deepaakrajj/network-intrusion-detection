"""
Step 6: Honest model selection + training-size experiment.

1. Split normal traffic into THREE separate parts:
     train pool  -> fit models
     validation  -> choose k / gamma, using normal traffic ONLY (no attack labels)
     test        -> score once at the end (same test set as baseline.py)
2. Selection rule (needs no attack labels):
     pick the MOST complex setting whose false alarm rate on new validation
     normal traffic stays <= 6% (the 5% target + 1 point allowed gap).
3. Train the chosen models on 1k ... 40k normal flows and watch how
   test performance and the generalization gap change with more data.
Run:  python final_eval.py
Outputs: results_selection.csv, results_final.csv, recall_by_attack_final.csv,
         results_size.csv, size_plot.png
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
                             precision_score, recall_score, f1_score)

FILE = sys.argv[1] if len(sys.argv) > 1 else "wednesday_clean.csv"
SEED = 42
MAX_GAP = 0.06          # allowed false alarm rate on new normal traffic

# ---- Split (test set identical to baseline.py) ----
df = pd.read_csv(FILE)
X_all = df.drop(columns=["Label", "is_attack"])
rng = np.random.RandomState(SEED)
benign_idx = df.index[df["is_attack"] == 0].to_numpy().copy()
rng.shuffle(benign_idx)
test_benign = benign_idx[20000:40000]
val_idx = benign_idx[40000:60000]
train_pool = np.concatenate([benign_idx[:20000], benign_idx[60000:80000]])  # 40k
attacks = df[df["is_attack"] == 1]
share = 20000 / len(attacks)
test_attack = (attacks.groupby("Label", group_keys=False)
               .apply(lambda g: g.sample(len(g) if len(g) < 50 else int(len(g) * share),
                                         random_state=SEED))).index.to_numpy()
test_idx = np.concatenate([test_benign, test_attack])
y_test = df.loc[test_idx, "is_attack"].to_numpy()
labels_test = df.loc[test_idx, "Label"].to_numpy()

def squash(X):
    X = X.to_numpy(dtype=float)
    return np.sign(X) * np.log1p(np.abs(X))

def prepare(train_idx):
    scaler = StandardScaler().fit(squash(X_all.loc[train_idx]))
    return (scaler.transform(squash(X_all.loc[train_idx])),
            scaler.transform(squash(X_all.loc[val_idx])),
            scaler.transform(squash(X_all.loc[test_idx])))

def run(model, X_tr, X_va, X_te):
    """Fit, threshold at 5% of training normal, return all metrics."""
    t = time.time()
    model.fit(X_tr)
    s_tr = -model.score_samples(X_tr)
    s_va = -model.score_samples(X_va)
    s_te = -model.score_samples(X_te)
    thr = np.percentile(s_tr, 95)
    pred = (s_te > thr).astype(int)
    return {"Val false alarm": (s_va > thr).mean(),
            "ROC-AUC": roc_auc_score(y_test, s_te),
            "PR-AUC": average_precision_score(y_test, s_te),
            "Precision": precision_score(y_test, pred),
            "Recall": recall_score(y_test, pred),
            "F1": f1_score(y_test, pred),
            "Test false alarm": pred[y_test == 0].mean(),
            "Seconds": time.time() - t}, pred

# ---- 1. Choose k and gamma on VALIDATION normal traffic only ----
base_train = train_pool[:20000]
X_tr, X_va, X_te = prepare(base_train)
sel_rows = []
for k in [2, 5, 10, 20, 50, 100, 200]:
    m, _ = run(LocalOutlierFactor(n_neighbors=k, novelty=True, n_jobs=-1), X_tr, X_va, X_te)
    sel_rows.append({"Model": "LOF", "Setting": f"k={k}", "Value": k,
                     "Val false alarm": m["Val false alarm"]})
for g in [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0]:
    m, _ = run(OneClassSVM(kernel="rbf", gamma=g, nu=0.05), X_tr, X_va, X_te)
    sel_rows.append({"Model": "One-Class SVM", "Setting": f"gamma={g}", "Value": g,
                     "Val false alarm": m["Val false alarm"]})
sel = pd.DataFrame(sel_rows).round(4)
sel.to_csv("results_selection.csv", index=False)

ok = sel[sel["Val false alarm"] <= MAX_GAP]
best_k = int(ok[ok.Model == "LOF"]["Value"].min())               # smallest k = most complex
best_g = float(ok[ok.Model == "One-Class SVM"]["Value"].max())    # largest gamma = most complex
print("=== Model selection (validation normal traffic only) ===")
print(sel.to_string(index=False))
print(f"\nChosen: LOF k={best_k}, One-Class SVM gamma={best_g}")

def make(name):
    if name == "Isolation Forest":
        return IsolationForest(n_estimators=200, random_state=SEED, n_jobs=-1)
    if name == "LOF (tuned)":
        return LocalOutlierFactor(n_neighbors=best_k, novelty=True, n_jobs=-1)
    return OneClassSVM(kernel="rbf", gamma=best_g, nu=0.05)

NAMES = ["Isolation Forest", "LOF (tuned)", "One-Class SVM (tuned)"]

# ---- 2. Final test results with chosen settings (20k training) ----
final_rows, per_attack = [], {}
for name in NAMES:
    m, pred = run(make(name), X_tr, X_va, X_te)
    final_rows.append({"Model": name, **m})
    per_attack[name] = pd.Series(pred[y_test == 1]).groupby(labels_test[y_test == 1]).mean()
final = pd.DataFrame(final_rows).round(3)
by_attack = pd.DataFrame(per_attack).round(3)
by_attack.index.name = "Attack type (share detected)"
final.to_csv("results_final.csv", index=False)
by_attack.to_csv("recall_by_attack_final.csv")
print("\n=== Final test results (chosen settings, 20k training flows) ===")
print(final.to_string(index=False))
print("\n=== Recall by attack type ===")
print(by_attack.to_string())

# ---- 3. Training-size experiment ----
size_rows = []
for n in [1000, 2000, 5000, 10000, 20000, 40000]:
    X_tr, X_va, X_te = prepare(train_pool[:n])
    for name in NAMES:
        m, _ = run(make(name), X_tr, X_va, X_te)
        size_rows.append({"Train size": n, "Model": name, **m})
    print(f"  training size {n:,} done")
size = pd.DataFrame(size_rows).round(4)
size.to_csv("results_size.csv", index=False)
print("\n=== Training size vs. test ROC-AUC ===")
print(size.pivot(index="Train size", columns="Model", values="ROC-AUC").to_string())
print("\n=== Training size vs. false alarm on NEW normal traffic (target 0.05) ===")
print(size.pivot(index="Train size", columns="Model", values="Test false alarm").to_string())

fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
for name in NAMES:
    d = size[size.Model == name]
    axes[0].plot(d["Train size"], d["ROC-AUC"], "o-", label=name)
    axes[1].plot(d["Train size"], d["Test false alarm"], "o-", label=name)
axes[1].axhline(0.05, color="grey", lw=1, ls=":")
for ax, t in zip(axes, ["Test ROC-AUC", "False alarm rate on new normal traffic"]):
    ax.set_xscale("log"); ax.set_xlabel("Normal flows used for training"); ax.set_title(t)
axes[0].legend()
fig.suptitle("More training data vs. generalization")
fig.tight_layout()
fig.savefig("size_plot.png", dpi=150)
print("\nSaved results_selection.csv, results_final.csv, recall_by_attack_final.csv, "
      "results_size.csv, size_plot.png")
