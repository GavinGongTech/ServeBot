# Step 3 of the Model Process

from pathlib import Path # Common libraries to be imported
import argparse, joblib, numpy as np, pandas as pd
from sklearn.compose import ColumnTransformer # Column Transformer; transforms the data for efficient processing
from sklearn.pipeline import Pipeline # Pipeline to run all processing steps at once and store as its own process
from sklearn.preprocessing import OneHotEncoder, StandardScaler # Know these 
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import TimeSeriesSplit, GridSearchCV # The new modules here; TimeSeriesSplit and GridSearchCV
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.metrics import roc_auc_score, log_loss, brier_score_loss, accuracy_score
import matplotlib.pyplot as plt

WINDOWS = [5,10,20] # All of this is essentially the same as logistic_regression_model_2.py, with a few tweaks

def load(csv):
    df = pd.read_csv(csv, parse_dates=["tourney_date"])
    return df.sort_values("tourney_date").reset_index(drop=True)

def build_feature_lists(): # Build the feature lists by extracting the proper features; may extract more features come later in the future
    num_feats = (
        [f"delta_prev{k}_win_pct" for k in WINDOWS] +
        [f"delta_prev{k}_win_pct_surface" for k in WINDOWS] +
        ["delta_rank_at_match"]
    )
    for k in WINDOWS:
        num_feats += [
            f"p1_prev{k}_win_pct", f"p2_prev{k}_win_pct",
            f"p1_prev{k}_win_pct_surface", f"p2_prev{k}_win_pct_surface",
        ]
    num_feats += ["p1_rank_at_match","p2_rank_at_match"]
    cat_feats = ["surface","round"] # We are able to add more features in the future if we want to improve the model
    return num_feats, cat_feats

def build_preprocessor(num_feats, cat_feats): # Preprocessor; column transformer
    num_pipe = Pipeline([ # Pipeline
        ("imputer", SimpleImputer(strategy="constant", fill_value=0.0, add_indicator=True)),
        ("scaler", StandardScaler()), # Imputer and standard scalar; both are the same as before
    ])
    try: 
        ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False) # One-hot encoder to represent categorical data as numerical data, specifically binary vectors
    except TypeError:
        ohe = OneHotEncoder(handle_unknown="ignore", sparse=False)
    return ColumnTransformer([ # Column transformer; to get the data in compatible formats
        ("num", num_pipe, num_feats),
        ("cat", ohe, cat_feats),
    ])

def metrics(y, p):
    return dict(
        AUC=roc_auc_score(y,p),
        LogLoss=log_loss(y,p),
        Brier=brier_score_loss(y,p),
        Acc=accuracy_score(y,(p>=0.5).astype(int))
    )

def main(): # Watch the arguments; more arguments needed for running this script
    ap = argparse.ArgumentParser()
    ap.add_argument("--train_csv", type=Path, default=Path("match_level_2022_warmstart.csv"))
    ap.add_argument("--oos_csv",   type=Path, default=Path("match_level_2023_warmstart.csv"))
    ap.add_argument("--out",       type=Path, default=Path("models/match_logreg2_tuned.pkl"))
    ap.add_argument("--calibrator", choices=["sigmoid","isotonic"], default="sigmoid")
    args = ap.parse_args() 

    df_tr = load(args.train_csv) # Load the train and out-of-sample data
    df_ts = load(args.oos_csv)

    num_feats, cat_feats = build_feature_lists()
    X_tr = df_tr[num_feats+cat_feats]
    y_tr = df_tr["y_p1_won"].astype(int).values
    X_ts = df_ts[num_feats+cat_feats]
    y_ts = df_ts["y_p1_won"].astype(int).values

    pre = build_preprocessor(num_feats, cat_feats)

    base = Pipeline([
        ("prep", pre),
        ("logreg", LogisticRegression(max_iter=4000, solver="saga")) # Can change the type of solver; saga is an option
    ])

    grid = { # NEW: Use Grid Search to try EVERY COMBINATION of hyperparameters on time-ordered folds; 
        "logreg__penalty": ["l2","elasticnet"],
        "logreg__C": np.logspace(-3,1,9),
        "logreg__l1_ratio": [0.0,0.5,1.0],  # used only when elasticnet
    }
    cv = TimeSeriesSplit(n_splits=5)
    gs = GridSearchCV(base, grid, scoring="neg_log_loss", cv=cv, n_jobs=-1, refit=True)
    gs.fit(X_tr, y_tr) # Scores each combo by negative log loss
    print("Best params:", gs.best_params_, "CV neg_log_loss:", gs.best_score_) # Refit the best combo on the full train period

    tuned_base = gs.best_estimator_ # Same as before, calibration classifier
    model = CalibratedClassifierCV(tuned_base, method=args.calibrator, cv=3)
    model.fit(X_tr, y_tr)

    p_tr = model.predict_proba(X_tr)[:,1]
    p_ts = model.predict_proba(X_ts)[:,1]
    print("\n== Train metrics ==" , metrics(y_tr,p_tr))
    print("== 2023 OOS metrics ==", metrics(y_ts,p_ts))

    # Save reliability plot
    pt, pp = calibration_curve(y_ts, p_ts, n_bins=10, strategy="quantile")
    Path("plots").mkdir(exist_ok=True)
    plt.figure(); plt.plot([0,1],[0,1],'--'); plt.plot(pp,pt,marker='o')
    plt.xlabel("Predicted prob (p1 wins)"); plt.ylabel("Observed frequency")
    plt.title("Reliability (OOS, tuned logreg v2)")
    plt.tight_layout(); plt.savefig("plots/calibration_curve_oos_rich_tuned.png", dpi=160)

    # Save bundle (model + exact column order)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "features": list(X_tr.columns)}, args.out)
    print("Saved", args.out)

if __name__ == "__main__":
    main()