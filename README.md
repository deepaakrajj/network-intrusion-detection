# Network Intrusion Detection with Anomaly Detection (CICIDS2017)

Detecting network attacks with models that are trained **only on normal traffic** and never see a labelled attack.
Course project for CSE 598 Statistical Learning Theory, Arizona State University (Fall 2026).

**Authors:** Deepak Raj Vinoj Rajishree (MS CS, Cybersecurity) and Vishal Sasikumar (MS Robotics & Autonomous Systems, AI)

**Full report:** [`report.pdf`](report.pdf)

**Stack:** Python · scikit-learn (One-Class SVM, LOF, Isolation Forest) · pandas · NumPy · Matplotlib · CICIDS2017 (CICFlowMeter features)

![Robustness to hidden attacks in training data](contamination_plot.png)
*Just 1% hidden attacks in the training data cuts detection sharply for every model: the main finding of this project.*

## Pipeline

```mermaid
flowchart LR
    A[CICIDS2017<br/>Wednesday flows<br/>692,703 rows] --> B[Cleaning<br/>inf/NaN, duplicates,<br/>constant + copied columns]
    B --> C[610,492 flows<br/>62 features]
    C --> D[Split normal traffic<br/>train / validation / test]
    D --> E[Preprocess<br/>signed log + scaling<br/>fit on train only]
    E --> F[Detectors<br/>Isolation Forest<br/>LOF · One-Class SVM]
    F --> G[Threshold<br/>95th percentile of<br/>training scores]
    G --> H[Label-free model selection<br/>validation false alarms ≤ 6%]
    H --> I[Test once<br/>normal + DoS + Heartbleed]
```

## Why this matters

Real networks have lots of normal traffic but very few labelled attacks, and new attacks have no labels at all.
Anomaly-based detection learns what normal looks like and flags whatever does not fit. This is the same idea
behind cloud monitoring tools such as AWS GuardDuty and Microsoft Sentinel.

## Key results

Trained on 20,000 normal flows from the Wednesday traffic of CICIDS2017, tested on unseen normal traffic plus
DoS Hulk, GoldenEye, slowloris, Slowhttptest and Heartbleed attacks:

| Model | ROC-AUC | Precision | Recall | False alarm rate |
|---|---|---|---|---|
| Isolation Forest | 0.942 | 0.927 | 0.613 | 4.8% |
| Local Outlier Factor (k = 20) | 0.956 | 0.937 | 0.828 | 5.6% |
| **One-Class SVM (gamma = 0.03)** | **0.977** | **0.948** | **0.930** | **5.1%** |

- **Hyperparameters chosen without attack labels:** the most flexible setting whose false alarm rate on held-out
  normal traffic stays within 1 point of the 5% target.
- **Bias-variance trade-off is visible:** overly flexible settings memorise training traffic and raise false
  alarms on new traffic to as much as 25%.
- **No model catches every attack:** LOF misses all Heartbleed flows; Isolation Forest catches only 23% of GoldenEye.
- **Biggest weakness, contaminated training data:** hiding just 1% attack traffic in the training set drops LOF's
  ROC-AUC from 0.956 to 0.605 and the SVM's recall from 93% to 39%.

### Bias-variance trade-off

![Complexity sweep for LOF and One-Class SVM](tuning_plot.png)

### Learning curve

![Training size vs test performance](size_plot.png)

### ROC curves (baseline)

![ROC curves](roc_curves.png)

## Machine learning angle

Beyond security, this is a study of **one-class learning and generalization**:

- **One-class models:** Isolation Forest, Local Outlier Factor and One-Class SVM fit only on one class (normal data).
- **Generalization gap without labels:** the threshold fixes a 5% false alarm rate on training data; the false alarm
  rate on held-out normal data measures overfitting directly.
- **Bias-variance sweeps:** LOF neighbours (k = 2 to 200) and SVM kernel width (gamma = 0.001 to 1).
- **Learning curves:** 1,000 to 40,000 training samples; performance levels off after about 5,000 to 10,000.
- **Robustness:** contaminated training data, the same problem faced by anomaly detection on robot sensor or
  industrial telemetry data.

## How to run

1. Download `MachineLearningCSV.zip` from the
   [CIC-IDS2017 page](https://www.unb.ca/cic/datasets/ids-2017.html), unzip it, and copy
   `Wednesday-workingHours.pcap_ISCX.csv` into this folder.
2. Set up Python:
   ```
   python -m venv venv
   venv\Scripts\activate          # Windows  (source venv/bin/activate on Mac/Linux)
   pip install -r requirements.txt
   ```
3. Run the scripts in order:

| Script | What it does | Runtime |
|---|---|---|
| `explore.py` | Size, labels and data quality checks | ~10 s |
| `clean.py` | Removes broken values, duplicates and useless columns | ~30 s |
| `baseline.py` | Trains and tests the three detectors | ~20 s |
| `tuning.py` | Bias-variance sweep of LOF k and SVM gamma | ~2 min |
| `final_eval.py` | Label-free model selection, final test, learning curve | ~5-10 min |
| `contamination.py` | Hidden attacks in the training data | ~2 min |

All random steps use seed 42, so results are reproducible.

## Dataset

I. Sharafaldin, A. H. Lashkari, and A. A. Ghorbani, "Toward Generating a New Intrusion Detection Dataset and
Intrusion Traffic Characterization," ICISSP 2018. The data is not included in this repository.
