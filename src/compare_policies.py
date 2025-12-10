import argparse
import os
import joblib
import numpy as np
import pandas as pd
import json
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score

class MLP(nn.Module):
    def __init__(self,n):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n,256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256,128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128,1),
            nn.Sigmoid()
        )
    def forward(self,x):
        return self.net(x)

def load_split(path):
    return joblib.load(path)

def to_numeric_array(df):
    if isinstance(df, pd.DataFrame):
        return df.apply(pd.to_numeric, errors='coerce').fillna(0.0).values.astype(np.float32)
    return np.asarray(df, dtype=np.float32)

def compute_reward(action, loan_amnt, int_rate, true_default):
    if int(action) == 0:
        return 0.0
    if int(action) == 1 and int(true_default) == 0:
        return float(loan_amnt) * float(int_rate)
    if int(action) == 1 and int(true_default) == 1:
        return -float(loan_amnt)
    return 0.0

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--data_dir', default='data/processed')
    p.add_argument('--results_dir', default='results')
    p.add_argument('--out_csv', default='results/comparison_examples.csv')
    args = p.parse_args()

    os.makedirs(args.results_dir, exist_ok=True)

    train = load_split(os.path.join(args.data_dir,'train.pkl'))
    val = load_split(os.path.join(args.data_dir,'val.pkl'))
    test = load_split(os.path.join(args.data_dir,'test.pkl'))

    # load all arrays saved by train_rl.py
    loan_amnts = np.load(os.path.join(args.results_dir,'loan_amnts.npy'))
    int_rates = np.load(os.path.join(args.results_dir,'int_rates.npy'))
    y_all = np.load(os.path.join(args.results_dir,'y_all.npy'))
    behavior_actions = np.load(os.path.join(args.results_dir,'behavior_actions.npy')).reshape(-1)
    value_actions = np.load(os.path.join(args.results_dir,'value_actions.npy')).reshape(-1)

    # Load DL model and test features
    model_path = os.path.join(args.results_dir,'mlp.pth')
    if not os.path.exists(model_path):
        model_path = os.path.join(args.results_dir,'mlp.pth')
    test_split = load_split(os.path.join(args.data_dir,'test.pkl'))
    X_test_df = test_split['X']
    X_test_arr = to_numeric_array(X_test_df)
    # We need to compute DL predicted prob on the test portion only.
    # Recall earlier we stacked train+val+test into "all" arrays; find indices:
    n_train = load_split(os.path.join(args.data_dir,'train.pkl'))['X'].shape[0]
    n_val = load_split(os.path.join(args.data_dir,'val.pkl'))['X'].shape[0]
    n_test = X_test_arr.shape[0]
    start_idx = n_train + n_val
    end_idx = start_idx + n_test

    # Load model architecture and weights
    n_features = X_test_arr.shape[1]
    model = MLP(n_features)
    model.load_state_dict(torch.load(model_path, map_location='cpu'))
    model.eval()
    with torch.no_grad():
        probs_all = model(torch.tensor(np.vstack([to_numeric_array(load_split(os.path.join(args.data_dir,'train.pkl'))['X']),
                                                 to_numeric_array(load_split(os.path.join(args.data_dir,'val.pkl'))['X']),
                                                 X_test_arr]).astype(np.float32))).numpy().flatten()
    probs_test = probs_all[start_idx:end_idx]
    dl_pred_prob = probs_test
    dl_action = (dl_pred_prob < 0.5).astype(int)  # approve if predicted default prob < 0.5

    # value_actions and behavior_actions are for ALL samples; slice test portion
    behavior_test = behavior_actions[start_idx:end_idx].astype(int)
    value_test = value_actions[start_idx:end_idx].astype(int)
    loan_amnts_test = loan_amnts[start_idx:end_idx]
    int_rates_test = int_rates[start_idx:end_idx]
    y_test = y_all[start_idx:end_idx].astype(int)

    # Build dataframe of disagreements
    rows = []
    for i in range(n_test):
        rows.append({
            'idx': i,
            'loan_amnt': float(loan_amnts_test[i]),
            'int_rate': float(int_rates_test[i]),
            'true_default': int(y_test[i]),
            'dl_prob_default': float(dl_pred_prob[i]),
            'dl_action': int(dl_action[i]),
            'behavior_action': int(behavior_test[i]),
            'value_action': int(value_test[i]),
            'reward_if_dl_action': compute_reward(dl_action[i], loan_amnts_test[i], int_rates_test[i], y_test[i]),
            'reward_if_value_action': compute_reward(value_test[i], loan_amnts_test[i], int_rates_test[i], y_test[i]),
            'reward_if_behavior_action': compute_reward(behavior_test[i], loan_amnts_test[i], int_rates_test[i], y_test[i]),
        })
    df = pd.DataFrame(rows)
    # disagreements where DL != value policy
    disagree = df[df['dl_action'] != df['value_action']].copy()
    disagree.sort_values(by='loan_amnt', ascending=False, inplace=True)
    disagree.to_csv(args.out_csv, index=False)

    # summary stats
    def summary(actions, name):
        actions = np.asarray(actions).astype(int)
        acc_rate = actions.mean()
        rewards = np.array([compute_reward(a, loan_amnts_test[i], int_rates_test[i], y_test[i]) for i,a in enumerate(actions)])
        avg_per_applicant = rewards.mean()
        approved_idx = np.where(actions==1)[0]
        avg_per_approved = rewards[approved_idx].mean() if approved_idx.size>0 else 0.0
        return {'name': name, 'accept_rate': float(acc_rate), 'avg_per_applicant': float(avg_per_applicant), 'avg_per_approved': float(avg_per_approved), 'approved_count': int(approved_idx.size)}

    s_dl = summary(dl_action, 'DL_policy')
    s_behavior = summary(behavior_test, 'behavior_policy')
    s_value = summary(value_test, 'value_policy')

    print('Summary (test set):')
    print(json.dumps({'DL':s_dl,'behavior':s_behavior,'value':s_value}, indent=2))
    print('Saved disagreements to', args.out_csv)
