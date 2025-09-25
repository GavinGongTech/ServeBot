from pathlib import Path
import argparse, joblib
import pandas as pd
from sklearn.metrics import roc_auc_score, log_loss, brier_score_loss, accuracy_score
from sklearn.calibration import calibration_curve
import numpy as np
import matplotlib.pyplot as plt
# Evaluate the performance of the second logistic regression model on unseen test data (2023)

def load(csv):
    df = pd.read_csv(csv, parse_dates=["tourney_date"])
    return df.sort_values("tourney_date").reset_index(drop=True)

def ece(y, p, n_bins=10):
    q = np.quantile(p, np.linspace(0, 1, n_bins+1)); q[0], q[-1] = 0.0, 1.0
    idx = np.digitize(p, q, right=True) - 1
    out = 0.0
    for b in range(n_bins):
        m = idx == b
        if m.any():
            out += m.mean() * abs(p[m].mean() - y[m].mean())
    return out

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Evaluate a saved match-outcome model (with categorical features).")
    ap.add_argument("--model", type=Path, default=Path("models/match_logreg2.pkl"))
    ap.add_argument("--data",  type=Path, default=Path("match_level_2023_warmstart.csv"))
    ap.add_argument("--plots_dir", type=Path, default=Path("plots"))
    args = ap.parse_args()

    bundle = joblib.load(args.model)
    model, feats = bundle["model"], bundle["features"]

    df = load(args.data)
    X = df[feats].copy()                      # keep DataFrame (includes 'surface', 'round')
    y = df["y_p1_won"].astype(int).values

    p = model.predict_proba(X)[:, 1]

    print("== OOS metrics ==")
    print("AUC   :", roc_auc_score(y, p))
    print("LogLoss:", log_loss(y, p))
    print("Brier :", brier_score_loss(y, p))
    print("Acc@.5:", accuracy_score(y, (p >= 0.5).astype(int)))
    print("ECE(10):", ece(y, p, 10))

    args.plots_dir.mkdir(parents=True, exist_ok=True)
    pt, pp = calibration_curve(y, p, n_bins=10, strategy="quantile")
    plt.figure(); plt.plot([0,1],[0,1],'--'); plt.plot(pp, pt, marker='o')
    plt.xlabel("Predicted prob (p1 wins)"); plt.ylabel("Observed frequency")
    plt.title("Reliability (OOS)")
    plt.tight_layout(); plt.savefig(args.plots_dir / "calibration_curve_oos_rich.png", dpi=160)
    print("Saved", args.plots_dir / "calibration_curve_oos_rich.png")