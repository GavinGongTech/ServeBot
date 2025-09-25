# Historical Gradient Boosted Classifier 
# Utilizes time-series cross-validated grid search, calibrates probabilities

# We pull in the usual machine learning toolkit and libraries here that I have been using before
# Different model class is the HGB
# Model form: an ensemble of shallow trees added sequentially to reduce loss (gradient boosting). Naturally nonlinear and learns interactions (e.g., form on clay × round).
from pathlib import Path
import argparse, joblib, numpy as np, pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder # Convert categorical data to numerical data
from sklearn.impute import SimpleImputer # Take care of undefined values, ensure data processing not impeded by edge cases
from sklearn.pipeline import Pipeline # Pipeline to facilitate the steps in the learning process in a batch evaluation
from sklearn.model_selection import TimeSeriesSplit, GridSearchCV # TimeSeriesSplit and Grid Search for fine-tuning hyperparameters
from sklearn.calibration import CalibratedClassifierCV, calibration_curve # Calibration Classifier
from sklearn.metrics import roc_auc_score, log_loss, brier_score_loss, accuracy_score
from sklearn.ensemble import HistGradientBoostingClassifier
# New: We use historical gradient boosted classifier; this is 
# A FAST, REGULARIZED gradient-boosted tree
import matplotlib.pyplot as plt

WINDOWS=[5,10,20]
def load(csv): # Loads in the csv of data, and sorts them chronologically, avoids time leakage
    df=pd.read_csv(csv, parse_dates=["tourney_date"])
    return df.sort_values("tourney_date").reset_index(drop=True)

def features(): # Incorporates the delta + the individual player win percentages, specific to the surfaces and ranks
    num=[*(f"delta_prev{k}_win_pct" for k in WINDOWS),
         *(f"delta_prev{k}_win_pct_surface" for k in WINDOWS),
         "delta_rank_at_match"]
    for k in WINDOWS:
        num += [f"p1_prev{k}_win_pct", f"p2_prev{k}_win_pct",
                f"p1_prev{k}_win_pct_surface", f"p2_prev{k}_win_pct_surface"]
    num += ["p1_rank_at_match","p2_rank_at_match"]
    cat=["surface","round"]
    return num, cat

def preprocessor(num, cat): # We don't need to scale because using a gradient-boosted tree
    # We just need to incorporate the imputer, and the one-hot-encoder 
    # Trees don’t need scaling; impute + one-hot is enough
    num_imp = SimpleImputer(strategy="constant", fill_value=0.0, add_indicator=True)
    try: # handle undefined values
        ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError: # Convert surface/round columns to 0/1 (numerical) columns without time leakage
        ohe = OneHotEncoder(handle_unknown="ignore", sparse=False)
    return ColumnTransformer([("num", num_imp, num), ("cat", ohe, cat)])

def metrics(y,p): # Set of metrics; have been constant across the duration of the project
    return dict(AUC=float(roc_auc_score(y,p)),
                LogLoss=float(log_loss(y,p)),
                Brier=float(brier_score_loss(y,p)),
                Acc=float(accuracy_score(y,(p>=0.5).astype(int))))

if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--train_csv", type=Path, default=Path("data/tennis_atp/match_level_2022_warmstart.csv"))
    ap.add_argument("--oos_csv",   type=Path, default=Path("data/tennis_atp/match_level_2023_warmstart.csv"))
    ap.add_argument("--out",       type=Path, default=Path("models/hgb_v1.pkl"))
    ap.add_argument("--calibrator", choices=["sigmoid","isotonic"], default="sigmoid")
    args=ap.parse_args()
    # Main processing pipeline; load the data, extract relevant features, run the pre-processor (yawn)

    df_tr, df_ts = load(args.train_csv), load(args.oos_csv)
    num, cat = features()
    X_tr, y_tr = df_tr[num+cat], df_tr["y_p1_won"].astype(int).values
    X_ts, y_ts = df_ts[num+cat], df_ts["y_p1_won"].astype(int).values

    pre = preprocessor(num, cat)
    base = Pipeline([ # Establish the pipeline using ml library; we use the historical gradient-boosted classifer, 
        # HGB will train an ensemble of shallow decision trees, each correcting previous errors
        # Gradient boosting, so we slowly optimize towards convergence 
        ("prep", pre), # Prep so hyperparameter search uses the same preprocessing every time to avoid time leakage
        ("hgb", HistGradientBoostingClassifier( # Some default parameters; 
            learning_rate=0.05, max_leaf_nodes=31, # Learning rate; intentionally small for stability and to prevent vanishing gradient problem
            min_samples_leaf=20, l2_regularization=0.1, # Leaf node max to 31 for tree complexity
            early_stopping=True, validation_fraction=0.1, # Important for regularization
            random_state=0)) # l2 regularization; self-explanatory
            # early stopping; stops early when convergence met, no unnecessary runtime
            # Fraction of data taken for validation is 0.1
    ])
    # Essentially, HGB model is more of a NON_LINEAR model that helps to find relationships that lienar models may miss

    grid = { # Now we do time-series + grid search; important for model selection
        "hgb__learning_rate": [0.03, 0.05, 0.1],
        "hgb__max_leaf_nodes": [15, 31, 63],
        "hgb__min_samples_leaf": [10, 20, 50],
        "hgb__l2_regularization": [0.0, 0.1, 0.5],
    }
    cv = TimeSeriesSplit(n_splits=5) # Prevent time leakage
    gs = GridSearchCV(base, grid, scoring="neg_log_loss", cv=cv, n_jobs=-1, refit=True)
    gs.fit(X_tr, y_tr) # Grid search finds the optimal combination of hyperparameters
    print("Best params:", gs.best_params_)

    tuned = gs.best_estimator_ # Probabiltiy calibration; same as other models
    model = CalibratedClassifierCV(tuned, method=args.calibrator, cv=3)
    model.fit(X_tr, y_tr)

    p_tr = model.predict_proba(X_tr)[:,1] # Evaluate and plot reliability
    p_ts = model.predict_proba(X_ts)[:,1]
    print("\n== Train ==", metrics(y_tr, p_tr))
    print("== 2023 OOS ==", metrics(y_ts, p_ts))

    Path("plots").mkdir(exist_ok=True)
    pt, pp = calibration_curve(y_ts, p_ts, n_bins=10, strategy="quantile")
    plt.figure(); plt.plot([0,1],[0,1],'--'); plt.plot(pp, pt, marker='o')
    plt.xlabel("Predicted prob (p1 wins)"); plt.ylabel("Observed frequency")
    plt.title("Reliability (OOS, HGB v1)")
    plt.tight_layout(); plt.savefig("plots/calibration_curve_oos_hgb_v1.png", dpi=160)

    args.out.parent.mkdir(parents=True, exist_ok=True) # Save the model, obtain the plot
    joblib.dump({"model": model, "features": list(X_tr.columns)}, args.out)
    print("Saved", args.out)