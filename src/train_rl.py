import argparse
import os
import joblib
import numpy as np
import pandas as pd
import json
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

def load_split(path):
    return joblib.load(path)

def compute_reward(action, loan_amnt, int_rate, true_default):
    if int(action) == 0:
        return 0.0
    if int(action) == 1 and int(true_default) == 0:
        return float(loan_amnt) * float(int_rate)
    if int(action) == 1 and int(true_default) == 1:
        return -float(loan_amnt)
    return 0.0

def df_to_numeric_array(df):
    if isinstance(df, pd.DataFrame):
        df_num = df.apply(pd.to_numeric, errors='coerce').fillna(0.0)
        return df_num.values.astype(np.float32)
    return np.asarray(df, dtype=np.float32)

def build_data_arrays(data_dir):
    tr = load_split(os.path.join(data_dir,'train.pkl'))
    val = load_split(os.path.join(data_dir,'val.pkl'))
    test = load_split(os.path.join(data_dir,'test.pkl'))
    X_tr,y_tr,la_tr,ir_tr = tr['X'], tr['y'], tr['orig_loan_amnt'], tr['orig_int_rate']
    X_va,y_va,la_va,ir_va = val['X'], val['y'], val['orig_loan_amnt'], val['orig_int_rate']
    X_te,y_te,la_te,ir_te = test['X'], test['y'], test['orig_loan_amnt'], test['orig_int_rate']

    X_tr_arr = df_to_numeric_array(X_tr)
    X_va_arr = df_to_numeric_array(X_va)
    X_te_arr = df_to_numeric_array(X_te)

    X_all = np.vstack([X_tr_arr, X_va_arr, X_te_arr]).astype(np.float32)
    y_all = np.concatenate([y_tr.values, y_va.values, y_te.values], axis=0).astype(int)
    loan_amnts = np.concatenate([la_tr, la_va, la_te], axis=0).astype(float)
    int_rates = np.concatenate([ir_tr, ir_va, ir_te], axis=0).astype(float)

    return (X_tr_arr, y_tr.values, X_va_arr, y_va.values, X_te_arr, y_te.values,
            X_all, y_all, loan_amnts, int_rates)

def train_behavior_policy(X_tr, y_tr, X_va, y_va, X_all):
    rf = RandomForestClassifier(n_estimators=200, class_weight='balanced', random_state=42, n_jobs=-1)
    X_rf = np.vstack([X_tr, X_va])
    y_rf = np.concatenate([y_tr, y_va], axis=0).astype(int)
    rf.fit(X_rf, y_rf)
    prob_default = rf.predict_proba(X_all)[:,1]
    # behavior action heuristic: approve when predicted default prob < 0.5
    actions = (prob_default < 0.5).astype(float).reshape(-1,1)
    return rf, prob_default, actions

def train_default_model(X_tr, y_tr, X_va, y_va, X_test):
    lr = LogisticRegression(max_iter=1000)
    X_rf = np.vstack([X_tr, X_va])
    y_rf = np.concatenate([y_tr, y_va], axis=0).astype(int)
    lr.fit(X_rf, y_rf)
    prob_default_test = lr.predict_proba(X_test)[:,1]
    return lr, prob_default_test

def expected_reward_if_approve(prob_default, loan_amnts, int_rates):
    # expected reward = (1 - p_default) * loan_amnt * int_rate - p_default * loan_amnt
    return (1.0 - prob_default) * loan_amnts * int_rates - prob_default * loan_amnts

def evaluate_policy(actions, loan_amnts, int_rates, y_true):
    n = len(actions)
    rewards = np.zeros(n, dtype=float)
    for i in range(n):
        rewards[i] = compute_reward(actions[i], loan_amnts[i], int_rates[i], y_true[i])
    return float(rewards.mean()), rewards

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--data_dir', default='data/processed')
    p.add_argument('--out_dir', default='results')
    args = p.parse_args()

    X_tr, y_tr, X_va, y_va, X_te, y_te, X_all, y_all, loan_amnts, int_rates = build_data_arrays(args.data_dir)

    os.makedirs(args.out_dir, exist_ok=True)

    # 1) behavior policy (RF) trained on train+val
    rf, behavior_prob_all, behavior_actions = train_behavior_policy(X_tr, y_tr, X_va, y_va, X_all)
    behavior_value, _ = evaluate_policy(behavior_actions.flatten(), loan_amnts, int_rates, y_all)

    # 2) value-maximizing policy using a default-prob model (Logistic Regression)
    lr, prob_default_test = train_default_model(X_tr, y_tr, X_va, y_va, X_all)
    # compute expected reward for approving for each sample
    er_approve = expected_reward_if_approve(prob_default_test, loan_amnts, int_rates)
    # choose action that maximizes expected reward: approve if er_approve > 0
    value_actions = (er_approve > 0).astype(float).reshape(-1,1)
    value_policy_value, value_rewards = evaluate_policy(value_actions.flatten(), loan_amnts, int_rates, y_all)

    # 3) baselines
    approve_all_actions = np.ones_like(value_actions)
    approve_all_value, _ = evaluate_policy(approve_all_actions.flatten(), loan_amnts, int_rates, y_all)
    deny_all_actions = np.zeros_like(value_actions)
    deny_all_value, _ = evaluate_policy(deny_all_actions.flatten(), loan_amnts, int_rates, y_all)

    # Save metrics
    metrics = {
        'behavior_policy_estimated_value': behavior_value,
        'value_policy_estimated_value': value_policy_value,
        'approve_all_value': approve_all_value,
        'deny_all_value': deny_all_value
    }
    with open(os.path.join(args.out_dir, 'rl_metrics.json'), 'w') as f:
        json.dump(metrics, f, indent=2)

    # Save some artifacts for inspection
    joblib.dump(rf, os.path.join(args.out_dir, 'behavior_rf.joblib'))
    joblib.dump(lr, os.path.join(args.out_dir, 'value_lr.joblib'))
    # save dataset-level arrays (test split indices correspond to the latter portion)
    np.save(os.path.join(args.out_dir, 'loan_amnts.npy'), loan_amnts)
    np.save(os.path.join(args.out_dir, 'int_rates.npy'), int_rates)
    np.save(os.path.join(args.out_dir, 'y_all.npy'), y_all)
    np.save(os.path.join(args.out_dir, 'behavior_actions.npy'), behavior_actions)
    np.save(os.path.join(args.out_dir, 'value_actions.npy'), value_actions)

    print('Saved rl_metrics.json with values:')
    print(json.dumps(metrics, indent=2))
    print('Also saved behavior_rf.joblib, value_lr.joblib and action arrays in', args.out_dir)
