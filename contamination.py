"""
Step 7: Contaminated training data (fully unsupervised setting).

Real network logs already contain some hidden attacks. Here the 20,000
training flows are a mix of normal traffic and 0% ... 20% unlabeled attacks.
Models still treat everything they train on as "normal".
Test set is the same as in baseline.py / final_eval.py, and attacks used for
training are never reused in the test set.
Uses the settings chosen in final_eval.py (LOF k=20, One-Class SVM gamma=0.03).
Run:  python contamination.py
Outputs: results_contamination.csv, contamination_plot.png
"""
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.svm import OneClassSVM
from sklearn.metrics import roc_auc_score

FILE = sys.argv[1] if len(sys.argv) > 1 else "wednesday_clean.csv"
SEED = 42
N_TRAIN = 20000
BEST_K = 20        # chosen in final_eval.py
BEST_GAMMA = 0.03  # chosen in final_eval.py

# ---- Same test split as before ----
df = pd.read_csv(FILE)
X_all = df.drop(columns=["Label", "is_attack"])
rng = np.random.RandomState(SEED)
benign_idx = df.index[df["is_attack"] == 0].to_numpy().copy()
rng.shuffle(benign_idx)
test_benign = benign_idx[20000:40000]
attacks = df[df["is_attack"] == 1]
share = 20000 / len(attacks)
test_attack = (attacks.groupby("Label", group_keys=False)
               .apply(lambda g: g.sample(len(g) if len(g) < 50 else int(len(g) * share),
                                         random_state=SEED))).index.to_numpy()
test_idx = np.concatenate([test_benign, test_attack])
y_test = df.loc[test_idx, "is_attack"].to_numpy()

# Attacks NOT in the test set can be mixed into training
attack_pool = np.setdiff1d(attacks.index.to_numpy(), test_attack)
rng2 = np.random.RandomState(SEED)
rng2.shuffle(attack_pool)

def squash(X):
    X = X.to_numpy(dtype=float)
    return np.sign(X) * np.log1p(np.abs(X))

def models():
    return {
        "Isolation Forest": IsolationForest(n_estimators=200, random_state=SEED, n_jobs=-1),
        "LOF (tuned)": LocalOutlierFactor(n_neighbors=BEST_K, novelty=True, n_jobs=-1),
        "One-Class SVM (tuned)": OneClassSVM(kernel="rbf", gamma=BEST_GAMMA, nu=0.05),
    }

rows = []
for rate in [0.0, 0.01, 0.02, 0.05, 0.10, 0.20]:
    n_att = int(N_TRAIN * rate)
    train_idx = np.concatenate([benign_idx[:N_TRAIN - n_att], attack_pool[:n_att]])
    scaler = StandardScaler().fit(squash(X_all.loc[train_idx]))
    X_tr = scaler.transform(squash(X_all.loc[train_idx]))
    X_te = scaler.transform(squash(X_all.loc[test_idx]))
    for name, model in models().items():
        model.fit(X_tr)
        s_tr = -model.score_samples(X_tr)
        s_te = -model.score_samples(X_te)
        thr = np.percentile(s_tr, 95)
        pred = (s_te > thr).astype(int)
        rows.append({"Contamination": rate, "Model": name,
                     "ROC-AUC": roc_auc_score(y_test, s_te),
                     "Recall": pred[y_test == 1].mean(),
                     "Test false alarm": pred[y_test == 0].mean()})
    print(f"  contamination {rate:.0%} done ({n_att:,} hidden attacks in training)")

res = pd.DataFrame(rows).round(4)
res.to_csv("results_contamination.csv", index=False)
for metric in ["ROC-AUC", "Recall", "Test false alarm"]:
    print(f"\n=== {metric} vs. share of hidden attacks in training ===")
    print(res.pivot(index="Contamination", columns="Model", values=metric).to_string())

fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
for name in res.Model.unique():
    d = res[res.Model == name]
    axes[0].plot(d["Contamination"] * 100, d["ROC-AUC"], "o-", label=name)
    axes[1].plot(d["Contamination"] * 100, d["Recall"], "o-", label=name)
for ax, t in zip(axes, ["Test ROC-AUC", "Recall (attacks caught)"]):
    ax.set_xlabel("Hidden attacks in training data (%)"); ax.set_title(t)
axes[0].legend()
fig.suptitle("Robustness to attacks hidden in the training data")
fig.tight_layout()
fig.savefig("contamination_plot.png", dpi=150)
print("\nSaved results_contamination.csv and contamination_plot.png")
