# 💼 Loan Policy Optimization — ML + Offline RL Project

An end-to-end machine learning and offline reinforcement learning project built using  
**LendingClub loan data (accepted_2007_to_2018.csv)** to learn an **approve/deny loan policy**  
that maximizes **financial return**.

This project follows all requirements from the official assignment brief. ✓

---

## 🚀 Project Overview

This project has two main goals:

### **1️⃣ Predict Loan Default (Supervised Deep Learning Model)**
- Build a PyTorch MLP classifier  
- Predict probability of default  
- Report **AUC** and **F1-score**  

### **2️⃣ Learn a Profit-Optimizing Loan Approval Policy (Offline RL Style)**
- Define RL environment: state, action, reward  
- Compute expected profit for each loan  
- Learn policy that maximizes expected financial reward  
- Report **Estimated Policy Value**  

A comparison is made between:
- DL policy  
- Behavior policy  
- Offline RL value policy  
- Approve-all & deny-all baselines  

---

## 📁 Folder Structure

```
loan-policy-optimization/
├── data/
│   └── accepted_2007_to_2018.csv
├── data/processed/
│   ├── train.pkl
│   ├── val.pkl
│   ├── test.pkl
│   └── preproc_objs.joblib
├── src/
│   ├── preprocess.py
│   ├── train_dl.py
│   ├── train_rl.py
│   └── compare_policies.py
├── results/
│   ├── dl_metrics.json
│   ├── rl_metrics.json
│   ├── comparison_examples.csv
│   ├── mlp.pth
│   ├── behavior_rf.joblib
│   └── value_lr.joblib
├── requirements.txt
└── README.md
```

---

## ⚙️ Installation

```bash
python -m venv venv
venv\Scripts\activate     # Windows
pip install -r requirements.txt
```

---

## 🧹 Preprocessing

```bash
python src/preprocess.py --input data/accepted_2007_to_2018.csv --out_dir data/processed
```

This:
- Cleans dataset  
- Encodes categorical variables  
- Scales numeric values  
- Creates train/val/test splits  

---

## 🤖 Train Deep Learning Model (DL Classifier)

```bash
python src/train_dl.py --data_dir data/processed --out_dir results
```

Outputs:
- `mlp.pth` (saved model)
- `dl_metrics.json` (AUC, F1, confusion matrix)

Example results:

| Metric | Value |
|-------|-------|
| **AUC** | 0.7208 |
| **F1-score** | 0.1437 |

---

## 🧠 Train Offline RL-Style Value Policy

```bash
python src/train_rl.py --data_dir data/processed --out_dir results
```

This script:
- Builds offline dataset  
- Trains a *behavior policy* using RandomForest  
- Trains a *value policy* using expected reward optimization  
- Evaluates policies  
- Saves `rl_metrics.json`

---

## 📊 Example RL Results (Actual Output)

| Policy | Accept Rate | Avg Reward / Applicant | Profitability |
|--------|-------------|------------------------|---------------|
| Approve All | 100% | **-1645.13** | ❌ Loss |
| Deny All | 0% | **0** | ⚪ Neutral |
| DL Policy | 97% | **-1401.36** | ❌ Loss |
| Behavior Policy | 97.5% | **-1445.36** | ❌ Loss |
| **Value Policy (Offline RL)** | **16.7%** | **+37.54** | ✅ **Profit** |

The RL-style value policy is the **only profitable strategy**.

---

## 🔍 Compare Policies (DL vs RL vs Behavior)

```bash
python src/compare_policies.py --data_dir data/processed --results_dir results --out_csv results/comparison_examples.csv
```

This generates:
- A CSV file of **cases where policies disagree**
- Summary statistics such as:
  - accept rates  
  - average reward per approved loan  
  - profit per applicant  

Useful for discussion in **Task 4 (Analysis)**.

---

## 🧠 Why Offline RL Works Here

Since loan approval is a **single-step decision**, offline RL reduces to selecting the action:

\[
a^*(s) = \arg\max \{ 0,\; E[\text{reward}|\text{approve}] \}
\]

Expected reward follows:

\[
E[R] = (1 - p_{default})(loan\_amnt \cdot int\_rate) - p_{default}(loan\_amnt)
\]

The RL value-policy approves only when this value is **positive**, resulting in **profitable decisions**.

---

## 📄 Final Report Checklist

Include:

- ✔ EDA summary  
- ✔ Feature selection reasoning  
- ✔ DL results (AUC, F1)  
- ✔ RL results (Estimated Policy Value)  
- ✔ Policy comparison with examples  
- ✔ Discussion: why RL is more aligned with business profit  
- ✔ Future improvements & limitations  

---

## 📝 Requirements

Stored in `requirements.txt`.  

If you see gym warnings:

```bash
pip install gymnasium
```

---

## 🙌 Author

**Your Name**  
Feel free to open issues or reach out for clarifications.

---

### ⭐ If you found this useful, don’t forget to ⭐ the repository!
