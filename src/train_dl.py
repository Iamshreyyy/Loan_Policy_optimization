import argparse
import os
import joblib
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import roc_auc_score, f1_score, classification_report, confusion_matrix
import numpy as np
import json
import pandas as pd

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

def to_numpy_float(df):
    if isinstance(df, (pd.DataFrame, pd.Series)):
        df_num = df.apply(pd.to_numeric, errors='coerce').fillna(0.0)
        return df_num.values.astype(np.float32)
    arr = np.array(df, dtype=np.float32)
    return arr

def train_model(Xtr,ytr,Xv,yv,Xt,yt,out_dir):
    Xtr_arr = to_numpy_float(Xtr)
    ytr_arr = np.asarray(ytr).astype(np.float32).reshape(-1,1)
    Xt_arr = to_numpy_float(Xt)
    yt_arr = np.asarray(yt).astype(np.float32).reshape(-1,1)
    print("shapes -> Xtr:", Xtr_arr.shape, "Xt:", Xt_arr.shape, "ytr:", ytr_arr.shape)
    Xtr_t = torch.tensor(Xtr_arr, dtype=torch.float32)
    ytr_t = torch.tensor(ytr_arr, dtype=torch.float32)
    Xt_t = torch.tensor(Xt_arr, dtype=torch.float32)
    yt_t = torch.tensor(yt_arr, dtype=torch.float32)
    model = MLP(Xtr_t.shape[1])
    opt = optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.BCELoss()
    loader = DataLoader(TensorDataset(Xtr_t,ytr_t), batch_size=1024, shuffle=True)
    for epoch in range(30):
        model.train()
        epoch_loss = 0.0
        for xb,yb in loader:
            pred = model(xb)
            loss = loss_fn(pred,yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
            epoch_loss += float(loss.detach().cpu().item()) * xb.size(0)
        epoch_loss /= len(loader.dataset)
        if (epoch+1) % 5 == 0:
            print(f"epoch {epoch+1:02d} loss {epoch_loss:.4f}")
    model.eval()
    with torch.no_grad():
        probs = model(Xt_t).numpy().flatten()
    preds = (probs>=0.5).astype(int)
    auc = roc_auc_score(yt_t.numpy(), probs)
    f1 = f1_score(yt_t.numpy(), preds)
    rep = classification_report(yt_t.numpy(), preds, output_dict=True)
    cm = confusion_matrix(yt_t.numpy(), preds).tolist()
    os.makedirs(out_dir, exist_ok=True)
    torch.save(model.state_dict(), os.path.join(out_dir,'mlp.pth'))
    with open(os.path.join(out_dir,'dl_metrics.json'),'w') as f:
        json.dump({'auc':float(auc),'f1':float(f1),'report':rep,'confusion_matrix':cm}, f)
    print('dl metrics saved to', out_dir)
    print('AUC:', auc, 'F1:', f1)

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--data_dir', default='data/processed')
    p.add_argument('--out_dir', default='results')
    args = p.parse_args()
    train = load_split(os.path.join(args.data_dir,'train.pkl'))
    val = load_split(os.path.join(args.data_dir,'val.pkl'))
    test = load_split(os.path.join(args.data_dir,'test.pkl'))
    Xtr,ytr = train['X'], train['y']
    Xv,yv = val['X'], val['y']
    Xt,yt = test['X'], test['y']
    train_model(Xtr,ytr,Xv,yv,Xt,yt,args.out_dir)
