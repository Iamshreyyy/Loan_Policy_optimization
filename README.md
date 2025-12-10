# 💼 Loan Policy Optimization — ML + Offline RL Project

This project explores how to improve loan approval decisions using a mix of  
**supervised machine learning** and **offline reinforcement learning** on the  
LendingClub dataset (`accepted_2007_to_2018.csv`).  

The main idea:  
> Instead of just predicting whether someone will default, can we learn a policy  
> that **maximizes financial profit** when approving or denying loans?

---

## 🚀 Project Summary

This project implements two different decision strategies:

### **1️⃣ Supervised Deep Learning (PyTorch MLP)**
- Predicts the probability of default  
- Evaluated using **AUC** and **F1-score**

### **2️⃣ Offline RL–style Value Policy**
- Uses expected financial reward for each applicant  
- Approves only when **expected profit > expected loss**  
- Evaluated using **Estimated Policy Value** (profit per applicant)

This gives a realistic comparison between **classification accuracy** vs **profitability** —  
and shows why businesses care more about *value* than pure predictions.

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
│   ├── mlp.pth
│   ├── behavior_rf.joblib
│   └── value_lr.joblib
├── requirements.txt
└── README.md
```

---

## ⚙️ Setup Instructions

### Create virtual environment & install dependencies
```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

---

## 🧹 Step 1 — Data Preprocessing

```bash
python src/preprocess.py --input data/accepted_2007_to_2018.csv --out_dir data/processed
```

This script:
- Cleans raw dataset  
- Handles missing values  
- Encodes categorical features  
- Scales numerical features  
- Produces train/val/test splits  

---

## 🤖 Step 2 — Train Deep Learning Model (Default Prediction)

```bash
python src/train_dl.py --data_dir data/processed --out_dir results
```

Outputs:
- `mlp.pth` — trained PyTorch model  
- `dl_metrics.json` — includes AUC, F1, confusion matrix  

### **Latest Results**
| Metric | Value |
|-------|-------|
| **AUC** | 0.72 |
| **F1-score** | 0.14 |

AUC is good; F1 is low due to imbalance — expected on LendingClub data.

---

## 🧠 Step 3 — Train Offline RL-Style Value Policy

```bash
python src/train_rl.py --data_dir data/processed --out_dir results
```

This script:
- Creates a behavior policy  
- Computes expected reward for each applicant  
- Learns the **value-optimal** approve/deny rule  
- Saves `rl_metrics.json`

---

## 📊 Key RL Results (Profitability)

| Policy | Accept Rate | Avg Reward / Applicant | Verdict |
|--------|-------------|------------------------|---------|
| Approve All | 100% | **-1645.13** | ❌ Huge losses |
| Deny All | 0% | **0.0** | ⚪ Baseline |
| DL Policy (0.5 threshold) | 97% | **-1401.36** | ❌ Not profitable |
| Behavior Policy | 97.5% | **-1445.36** | ❌ Not profitable |
| **Value Policy (RL-style)** | **16.7%** | **+37.54** | ✅ **Profitable** |

**Insight:**  
Optimizing “profit” (RL value policy) is far better than optimizing “accuracy” (DL classifier).

---

## 🔍 Step 4 — Compare Policies (Very Useful for Report)

```bash
python src/compare_policies.py --data_dir data/processed --results_dir results --out_csv results/comparison_examples.csv
```

This generates:
- `comparison_examples.csv` — rows where DL and RL disagree  
- Summary of:
  - accept rates  
  - avg reward per approved loan  
  - avg reward per applicant  

Great for writing Task 4 analysis.

---

## 🧠 How the Value Policy Works (Human Explanation)

1. Predict probability of default: `p_default`  
2. Compute **expected reward**:

   ```
   E[R] = (1 - p_default)*(loan_amnt * int_rate) - p_default*(loan_amnt)
   ```

3. Approve the loan **only if** expected reward > 0  
4. Deny otherwise  

This is the mathematically correct RL solution for a one-step decision problem.

---

## 🗓 Project Timeline

- **Dec 8, 2025** — Dataset exploration, preprocessing pipeline  
- **Dec 9, 2025** — Deep learning model training, evaluation  
- **Dec 10, 2025** — Value-based offline RL policy + analysis and report  

---

## 📄 Deliverables for the Assignment

- ✔ Supervised DL model (+ AUC & F1)  
- ✔ Offline RL environment & reward definition  
- ✔ Learned approval policy (value-based)  
- ✔ Estimated Policy Value  
- ✔ Policy comparison + examples  
- ✔ README + clean repo  
- ✔ Final report (PDF)

---

## 👨‍💻 Author

Feel free to connect or open issues if you'd like to discuss improvements or ideas.

**Your Name**  
Email: `your-email@example.com`

---
