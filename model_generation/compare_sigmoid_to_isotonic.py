from pathlib import Path
import joblib, pandas as pd, numpy as np
from sklearn.metrics import roc_auc_score, log_loss, brier_score_loss, accuracy_score

# In order to decipher whether to use the isotonic or the sigmoid method for logistic regression, I
# compared the models using the script here and ran it on the two models
# As of now: match_logreg1.pkl contains the sigmoid function model
# And match_logreg1_iso.pkl contains the isotonic function model

# Metrics not particularly different here: for convenience we pick the sigmoid function model
"""
(tennis-confidence) gavinyu@Gavins-MBP Tennis_Bot % python compare_sigmoid_to_isotonic.py
sigmoid {'AUC': 0.6832937178769346, 'LogLoss': 0.6468528302288069, 'Brier': 0.22538209543313778, 'Acc@0.5': 0.6416610850636303, 'ECE': np.float64(0.02709539097537776)}
isotonic {'AUC': 0.683638278131909, 'LogLoss': 0.6498518870412963, 'Brier': 0.22607697117470538, 'Acc@0.5': 0.6302746148693905, 'ECE': np.float64(0.041490284416286535)}
"""

def load(csv):
    df = pd.read_csv(csv, parse_dates=["tourney_date"]).sort_values("tourney_date")
    return df

def ece(y, p, n_bins=10):
    q = np.quantile(p, np.linspace(0, 1, n_bins+1)); q[0], q[-1] = 0.0, 1.0
    idx = np.digitize(p, q, right=True) - 1
    out = 0.0
    for b in range(n_bins):
        m = idx == b
        if m.any():
            out += m.mean() * abs(p[m].mean() - y[m].mean())
    return out

def score(model_path, csv):
    bundle = joblib.load(model_path)
    model, feats = bundle["model"], bundle["features"]
    df = load(csv)
    X = df[feats].astype(float).values
    y = df["y_p1_won"].astype(int).values
    p = model.predict_proba(X)[:,1]
    return {
        "AUC": roc_auc_score(y, p),
        "LogLoss": log_loss(y, p),
        "Brier": brier_score_loss(y, p),
        "Acc@0.5": accuracy_score(y, (p>=0.5).astype(int)),
        "ECE": ece(y, p, 10),
    }

if __name__ == "__main__":
    csv = "match_level_2023_warmstart.csv"
    for name, path in [
        ("sigmoid",  "models/match_logreg1.pkl"),
        ("isotonic", "models/match_logreg1_iso.pkl"),
    ]:
        print(name, score(path, csv))