"""Train transparent ML components for DisputeIQ using the transaction ledger.

The original demonstration ledger has no adjudicated fraud/AML labels. Therefore
this script creates weak labels from documented heuristics. Reported metrics are
proxy-label agreement, NOT real fraud-detection performance.
"""
from __future__ import annotations
import json, os, time
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, f1_score, precision_score, recall_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
import joblib
FEATURES=["log_amount","amount_to_median","hour","is_night","new_counterparty","balance_drain_ratio","is_online","is_transfer","recent_txn_count","status_exception","is_weekend"]

def build_features(df):
    x=df.copy(); x["timestamp"]=pd.to_datetime(x.timestamp,errors="coerce"); x=x.sort_values(["account","timestamp"])
    x["log_amount"]=np.log1p(x.amount.clip(lower=0)); x["hour"]=x.timestamp.dt.hour.fillna(12); x["is_night"]=(x.hour<6).astype(int)
    x["balance_drain_ratio"]=x.amount/(x.old_balance.abs()+1)
    x["is_online"]=(x.channel=="Online").astype(int); x["is_transfer"]=(x.type=="TRANSFER").astype(int)
    x["status_exception"]=(~x.status.isin(["OK","RETURNED_UNPAID"])).astype(int); x["is_weekend"]=(x.timestamp.dt.dayofweek>=5).astype(int)
    x["amount_to_median"]=0.0; x["new_counterparty"]=0; x["recent_txn_count"]=0
    for account,g in x.groupby("account",sort=False):
        med=g.amount.shift(1).rolling(8,min_periods=1).median().fillna(g.amount.median())
        x.loc[g.index,"amount_to_median"]=(g.amount/(med+1)).values
        prior=set()
        for idx,row in g.iterrows():
            x.loc[idx,"new_counterparty"]=int(bool(row.counterparty) and row.counterparty not in prior)
            prior.add(row.counterparty)
        for idx,row in g.iterrows():
            x.loc[idx,"recent_txn_count"]=int(((g.timestamp-row.timestamp).abs()<=pd.Timedelta(days=1)).sum()-1)
    return x

def weak_labels(x):
    # Deliberately explicit weak supervision; not a substitute for confirmed fraud labels.
    y=((x.is_night==1)&(x.new_counterparty==1)&(x.amount_to_median>=2)) | (x.status_exception==1) | ((x.balance_drain_ratio>=.9)&(x.new_counterparty==1)) | ((x.is_transfer==1)&(x.amount>=8000)&(x.amount<10000))
    return y.astype(int)

def train(csv_path, out_dir="artifacts"):
    os.makedirs(out_dir,exist_ok=True); df=pd.read_csv(csv_path)
    for c in ["amount","old_balance","new_balance"]: df[c]=pd.to_numeric(df[c],errors="coerce").fillna(0)
    x=build_features(df); y=weak_labels(x); X=x[FEATURES].replace([np.inf,-np.inf],np.nan)
    if y.nunique()<2: raise ValueError("Weak-label generation produced one class only; provide more varied transaction history.")
    # Hold out entire accounts to reduce leakage from repeated customer histories.
    splitter=GroupShuffleSplit(n_splits=1,test_size=.25,random_state=42)
    train_idx,test_idx=next(splitter.split(X,y,groups=x.account))
    Xtr,Xte=X.iloc[train_idx],X.iloc[test_idx]; ytr,yte=y.iloc[train_idx],y.iloc[test_idx]
    if ytr.nunique()<2 or yte.nunique()<2:
        raise ValueError("Account-grouped split did not contain both proxy classes; generate a larger/more varied ledger.")
    model=Pipeline([("imputer",SimpleImputer(strategy="median")),("rf",RandomForestClassifier(n_estimators=250,max_depth=8,min_samples_leaf=2,class_weight="balanced",random_state=42,n_jobs=-1))])
    t=time.time(); model.fit(Xtr,ytr); pred=model.predict(Xte); proba=model.predict_proba(Xte)[:,1]
    metrics={"n_rows":int(len(df)),"positive_proxy_labels":int(y.sum()),"positive_proxy_rate":float(y.mean()),"precision":float(precision_score(yte,pred,zero_division=0)),"recall":float(recall_score(yte,pred,zero_division=0)),"f1":float(f1_score(yte,pred,zero_division=0)),"roc_auc":float(roc_auc_score(yte,proba)) if yte.nunique()>1 else None,"confusion_matrix":confusion_matrix(yte,pred).tolist(),"runtime_seconds":round(time.time()-t,3),"label_definition":"Weak heuristic proxy labels; not ground-truth fraud labels.","validation_note":"Because proxy labels are generated from heuristics related to input features, metrics quantify reproduction of the synthetic labelling policy, not independent real-world fraud generalisation.","split_strategy":"GroupShuffleSplit by account to reduce account-history leakage.","random_state":42,"features":FEATURES}
    joblib.dump({"model":model,"features":FEATURES},os.path.join(out_dir,"fraud_rf.joblib"))
    iso=Pipeline([("scale",StandardScaler()),("iforest",IsolationForest(n_estimators=200,contamination="auto",random_state=42))]); iso.fit(X)
    joblib.dump({"model":iso,"features":FEATURES},os.path.join(out_dir,"aml_isolation_forest.joblib"))
    metrics["classification_report"]=classification_report(yte,pred,zero_division=0,output_dict=True)
    with open(os.path.join(out_dir,"training_metrics.json"),"w") as f: json.dump(metrics,f,indent=2)
    return metrics

if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser(); p.add_argument("--csv",default="data/transactions.csv"); p.add_argument("--out",default="artifacts"); a=p.parse_args(); print(json.dumps(train(a.csv,a.out),indent=2))
