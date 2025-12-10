# 💼 Loan Policy Optimization — ML + Offline RL Project

This project explores how to improve loan approval decisions using a mix of  
**supervised machine learning** and **offline reinforcement learning** on the  
LendingClub dataset (`accepted_2007_to_2018.csv`).  

The goal is simple:

> Instead of just predicting who might default, can we learn a policy that actually **maximizes financial profit** when approving or denying loans?

---

## 🚀 Project Summary

This project implements two decision strategies:

### **1️⃣ Supervised Deep Learning (PyTorch MLP)**
- Predicts the probability of default  
- Evaluated using **AUC** and **F1-score**

### **2️⃣ Offline RL–Style Value Policy**
- Uses expected financial reward for each loan  
- Approves only when **expected profit is positive**  
- Evaluated using **Estimated Policy Value** (average reward per applicant)

This lets us compare **prediction accuracy** vs **real profit** —  
and shows why businesses often prefer value-based decision-making.

---

## 📁 Project Structure

```
loan-policy-optimization/
├── data/
│   └── accepted_2007_to_2018.csv
├── data/processed/               # created by preprocessing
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
│   ├── behavior_rf.joblib
│   ├── value_lr.joblib
│   └── mlp.pth
├── requirements.txt
└── README.md
```

---

## ⚙️ Setup Instructions

```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

---

## 🧹 Step 1 — Preprocess the Dataset

```bash
python src/preprocess.py --input data/accepted_2007_to_2018.csv --out_dir data/processed
```

This script:
- Cleans and standardizes features  
- Encodes categorical data  
- Scales numerical features  
- Creates train/val/test splits  

---

## 🤖 Step 2 — Train the Deep Learning Model

```bash
python src/train_dl.py --data_dir data/processed --out_dir results
```

This trains a PyTorch MLP and outputs:
- `mlp.pth` (model weights)
- `dl_metrics.json` (AUC, F1, confusion matrix)

### Latest Results
| Metric | Value |
|-------|-------|
| **AUC** | 0.72 |
| **F1-score** | 0.14 |

AUC is decent; F1 is low due to heavy class imbalance (expected on this dataset).

---

## 🧠 Step 3 — Offline RL: Learn a Value-Based Approval Policy

```bash
python src/train_rl.py --data_dir data/processed --out_dir results
```

This script:
- Builds an offline dataset  
- Trains a behavior policy  
- Computes expected reward for approve/deny  
- Learns a **value-optimal** policy  
- Saves `rl_metrics.json`

---

## 🧠 Why Offline RL Works Here (Clean Explanation)

Loan approval is a **one-step decision** — you approve or deny once, and the outcome  
(repays or defaults) happens later. Because there is no sequence of actions or states,  
Offline RL becomes very simple:

### 👉 The optimal action is the one with the **higher expected profit**.

Here’s how expected reward works:

- If the borrower repays → you earn:  
  `loan_amount × interest_rate`
- If the borrower defaults → you lose:  
  `loan_amount`

So the expected reward of approving the loan is:

**Expected Reward =  
 (1 − p_default) × (loan_amount × interest_rate)  
 − p_default × loan_amount**

The policy rule is:

### ✔ **Approve only if Expected Reward > 0**  
### ✔ **Otherwise deny**

This aligns decisions directly with **financial value**, not prediction accuracy.

---

## 📊 Key RL Results (Profit Comparison)

| Policy | Accept Rate | Avg Reward / Applicant | Profitability |
|--------|-------------|------------------------|----------------|
| Approve All | 100% | **-1645.13** | ❌ Loss |
| Deny All | 0% | **0.0** | ⚪ Neutral |
| DL Policy | 97% | **-1401.36** | ❌ Loss |
| Behavior Policy | 97.5% | **-1445.36** | ❌ Loss |
| **Value Policy (Offline RL)** | **16.7%** | **+37.54** | ✅ **Profitable** |

### 💡 Insight:
The RL-style value policy is the **only** strategy that makes money.  
This shows why decision-making should be based on **expected financial reward**, not only classification accuracy.

---

## 🔍 Step 4 — Compare Policies (DL vs RL vs Behavior)

```bash
python src/compare_policies.py --data_dir data/processed --results_dir results --out_csv results/comparison_examples.csv
```

This produces:
- A CSV of applicants where DL and RL disagree  
- Acceptance rates for all policies  
- Average reward per approved loan  
- Average reward per applicant  

Perfect for Task 4 in your final report.

---

## 🗓 Project Timeline

- **Dec 8, 2025** → EDA, feature engineering, preprocessing  
- **Dec 9, 2025** → Trained supervised MLP, evaluated AUC & F1  
- **Dec 10, 2025** → Value-based offline RL policy, comparisons, final report  

---

## 📄 Assignment Deliverables Completed

- ✔ EDA and preprocessing  
- ✔ Supervised DL model (AUC/F1 reported)  
- ✔ Offline RL environment and reward definition  
- ✔ Learned RL-style approval policy  
- ✔ Estimated Policy Value (required metric)  
- ✔ Policy comparison with real examples  
- ✔ README + clean GitHub repo  
- ✔ Final report (PDF)  

---

## 👨‍💻 Author

If you’d like to discuss improvements or ideas, feel free to open an issue.  
**Your Name**  
Email: `your-email@example.com`

---
