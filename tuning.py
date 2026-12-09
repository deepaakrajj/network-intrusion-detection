"""
Step 5: Tuning experiment - the bias-variance trade-off.
Changes one complexity knob per model and measures:
  - Test ROC-AUC (how well attacks are ranked above normal traffic)
  - Test false alarm rate on NEW normal traffic.
    The threshold flags exactly 5% of TRAINING normal traffic, so a test
    false alarm rate far above 5% means the model overfit (memorized) training data.
Run:  python tuning.py
Outputs: results_tuning.csv, tuning_plot.png
"""
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import LocalOutlierFactor
from sklearn.svm import OneClassSVM
from sklearn.metrics import roc_auc_score

FILE = sys.argv[1] if len(sys.argv) > 1 else "wednesday_clean.csv"
SEED = 42
N_TRAIN = 20000
N_TEST_EACH = 20000

# ---- Same data split as baseline.py, so results are comparable ----
df = pd.read_csv(FILE)
X_all = df.drop(columns=["Label", "is_attack"])
rng = np.random.RandomState(SEED)
benign_idx = df.index[df["is_attack"] == 0].to_numpy().copy()
rng.shuffle(benign_idx)
train_idx = benign_idx[:N_TRAIN]
test_benign = benign_idx[N_TRAIN:N_TRAIN + N_TEST_EACH]
attacks = df[df["is_attack"] == 1]
share = N_TEST_EACH / len(attacks)
test_attack = (attacks.groupby("Label", group_keys=False)
               .apply(lambda g: g.sample(len(g) if len(g) < 50 else int(len(g) * share),
                                         random_state=SEED))).index.to_numpy()
test_idx = np.concatenate([test_benign, test_attack])

def squash(X):
    X = X.to_numpy(dtype=float)
    return np.sign(X) * np.log1p(np.abs(X))

scaler = StandardScaler().fit(squash(X_all.loc[train_idx]))
X_train = scaler.transform(squash(X_all.loc[train_idx]))
X_test = scaler.transform(squash(X_all.loc[test_idx]))
y_test = df.loc[test_idx, "is_attack"].to_numpy()

def evaluate(model):
    model.fit(X_train)
    train_scores = -model.score_samples(X_train)
    test_scores = -model.score_samples(X_test)
    thr = np.percentile(train_scores, 95)          # flags 5% of training normal
    test_far = (test_scores[y_test == 0] > thr).mean()
    recall = (test_scores[y_test == 1] > thr).mean()
    return roc_auc_score(y_test, test_scores), test_far, recall

rows = []
# Knob 1: LOF neighbours (small k = high variance, large k = high bias)
for k in [2, 5, 10, 20, 50, 100, 200]:
    auc, far, rec = evaluate(LocalOutlierFactor(n_neighbors=k, novelty=True, n_jobs=-1))
    rows.append({"Model": "LOF", "Knob": "n_neighbors", "Value": k,
                 "ROC-AUC": auc, "Test false alarm": far, "Recall": rec})
    print(f"LOF  k={k:<5} AUC={auc:.3f}  test false alarm={far:.3f}  recall={rec:.3f}")

# Knob 2: One-Class SVM gamma (small = smooth boundary, large = wiggly boundary)
for g in [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0]:
    auc, far, rec = evaluate(OneClassSVM(kernel="rbf", gamma=g, nu=0.05))
    rows.append({"Model": "One-Class SVM", "Knob": "gamma", "Value": g,
                 "ROC-AUC": auc, "Test false alarm": far, "Recall": rec})
    print(f"OCSVM gamma={g:<6} AUC={auc:.3f}  test false alarm={far:.3f}  recall={rec:.3f}")

res = pd.DataFrame(rows).round(4)
res.to_csv("results_tuning.csv", index=False)

# ---- Plot: AUC and test false alarm rate vs. the knob ----
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
for ax, (model, knob, label) in zip(axes, [("LOF", "n_neighbors", "LOF: n_neighbors (k)"),
                                            ("One-Class SVM", "gamma", "One-Class SVM: gamma")]):
    d = res[res.Model == model]
    ax.plot(d["Value"], d["ROC-AUC"], "o-", color="#2E86AB", label="Test ROC-AUC")
    ax.set_xscale("log"); ax.set_xlabel(label); ax.set_ylabel("ROC-AUC", color="#2E86AB")
    ax2 = ax.twinx()
    ax2.plot(d["Value"], d["Test false alarm"], "s--", color="#E4572E", label="Test false alarm rate")
    ax2.axhline(0.05, color="grey", lw=1, ls=":")
    ax2.set_ylabel("Test false alarm rate (target 0.05)", color="#E4572E")
    ax.set_title(label)
fig.suptitle("Complexity knob vs. generalization (trained on normal traffic only)")
fig.tight_layout()
fig.savefig("tuning_plot.png", dpi=150)
print("\nSaved results_tuning.csv and tuning_plot.png")
