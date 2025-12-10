import argparse
import os
import pandas as pd
import numpy as np
import joblib
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.model_selection import train_test_split

def load_and_filter(path):
    df = pd.read_csv(path, low_memory=False)
    m = {'Fully Paid':0, 'Charged Off':1, 'Default':1}
    df['target'] = df['loan_status'].map(m)
    df = df[df['target'].notna()].copy()
    return df

def select_and_preserve(df):
    wanted = ['loan_amnt','term','int_rate','installment','grade','sub_grade','emp_length','home_ownership','annual_inc','purpose','addr_state','dti','delinq_2yrs','fico_range_low','fico_range_high','open_acc','revol_util','total_acc','issue_d','target']
    cols = [c for c in wanted if c in df.columns] + ['target']
    cols = list(dict.fromkeys(cols))
    df = df[[c for c in cols if c in df.columns]].copy()
    if 'int_rate' in df.columns:
        df['int_rate'] = df['int_rate'].astype(str).str.rstrip('%').replace('nan',np.nan).astype(float)/100
    if 'revol_util' in df.columns:
        df['revol_util'] = df['revol_util'].astype(str).str.rstrip('%').replace('nan',np.nan).astype(float)
    if 'issue_d' in df.columns:
        df['issue_year'] = pd.to_datetime(df['issue_d'], errors='coerce').dt.year
        df.drop(columns=['issue_d'], inplace=True)
    if 'emp_length' in df.columns:
        df['emp_length'] = df['emp_length'].astype(str).replace({'10+ years':'10','< 1 year':'0'}).str.extract('(\d+)').astype(float)
    return df

def preprocess_and_split(df, out_dir):
    np.random.seed(42)
    df = df.reset_index(drop=True)
    if 'loan_amnt' in df.columns:
        orig_loan_amnt = df['loan_amnt'].astype(float).fillna(0).to_numpy()
    else:
        orig_loan_amnt = np.zeros(len(df), dtype=float)
    if 'int_rate' in df.columns:
        orig_int_rate = df['int_rate'].astype(float).fillna(0).to_numpy()
    else:
        orig_int_rate = np.zeros(len(df), dtype=float)
    num_cols = df.select_dtypes(include=['float','int']).columns.drop('target').tolist()
    cat_cols = df.select_dtypes(include=['object']).columns.tolist()
    imp = SimpleImputer(strategy='median')
    if num_cols:
        df[num_cols] = imp.fit_transform(df[num_cols])
    df[cat_cols] = df[cat_cols].fillna('missing')
    ohe_cols = [c for c in ['grade','home_ownership','purpose'] if c in df.columns]
    ohe = None
    if ohe_cols:
        ohe = OneHotEncoder(handle_unknown='ignore', sparse_output=False)
        arr = ohe.fit_transform(df[ohe_cols])
        ohe_df = pd.DataFrame(arr, index=df.index, columns=ohe.get_feature_names_out(ohe_cols))
        df = pd.concat([df.drop(columns=ohe_cols), ohe_df], axis=1)
    scaler = StandardScaler()
    num_cols = df.select_dtypes(include=['float','int']).columns.drop('target').tolist()
    if num_cols:
        df[num_cols] = scaler.fit_transform(df[num_cols])
    X = df.drop(columns='target')
    y = df['target'].astype(int)
    pos = np.arange(len(X))
    X_train, X_temp, y_train, y_temp, pos_train, pos_temp = train_test_split(X, y, pos, test_size=0.3, stratify=y, random_state=42)
    X_val, X_test, y_val, y_test, pos_val, pos_test = train_test_split(X_temp, y_temp, pos_temp, test_size=0.5, stratify=y_temp, random_state=42)
    os.makedirs(out_dir, exist_ok=True)
    joblib.dump({'X':X_train,'y':y_train,'orig_loan_amnt':orig_loan_amnt[pos_train],'orig_int_rate':orig_int_rate[pos_train]}, os.path.join(out_dir,'train.pkl'))
    joblib.dump({'X':X_val,'y':y_val,'orig_loan_amnt':orig_loan_amnt[pos_val],'orig_int_rate':orig_int_rate[pos_val]}, os.path.join(out_dir,'val.pkl'))
    joblib.dump({'X':X_test,'y':y_test,'orig_loan_amnt':orig_loan_amnt[pos_test],'orig_int_rate':orig_int_rate[pos_test]}, os.path.join(out_dir,'test.pkl'))
    joblib.dump({'imputer':imp,'scaler':scaler,'ohe':ohe}, os.path.join(out_dir,'preproc_objs.joblib'))

if __name__ == '__main__':
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument('--input', required=True)
    p.add_argument('--out_dir', default='data/processed')
    args = p.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    df = load_and_filter(args.input)
    df = select_and_preserve(df)
    preprocess_and_split(df, args.out_dir)
    print('preprocessing done, splits saved in', args.out_dir)
