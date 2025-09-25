# Second Logistic Regression Model:
# A more thorough version of the first model, as it will involve more detailed features than the first model

from pathlib import Path # Simple imports; pathlib for Paths
import argparse # Argparse for CLI arguments 
import joblib # Joblib to write the model to disk
import numpy as np # import numpy 
import pandas as pd # import pandas

from sklearn.compose import ColumnTransformer # Send numeric/categorical columns down different sub-pipelines
from sklearn.pipeline import Pipeline # Pipeline for running the steps together 

# Preprocessing transformers from SciKit-Learn that prepare your raw columns so the model can you use them
from sklearn.preprocessing import OneHotEncoder, StandardScaler # OneHotEncoder and StandardScaler are standard methodologies from SciKit-Learn 
from sklearn.impute import SimpleImputer # Fill the missing values (undefined) with values learning from the training data
# Recent-form features can be missing, so the imputer comes into function here; logistic regression cannot accept NaNs
# One-hot encoding is used to convert categorical data into a numerical format to be understood by machine learning algorithms
from sklearn.linear_model import LogisticRegression # Logistic Regression 
from sklearn.calibration import CalibratedClassifierCV # Calibration (same as the first logistic model)
from sklearn.metrics import roc_auc_score, log_loss, brier_score_loss, accuracy_score # Machine Learning Statistics 
from sklearn.inspection import permutation_importance # Permutation Importance; same as the stuff used in the first model
from sklearn.calibration import calibration_curve # calibration curve/reliability curve
import matplotlib.pyplot as plt # matplotlib

WINDOWS = [5, 10, 20]  # Sliding Window Approach to take matches; same as the first logistic model

# ---------- utilities ----------
def load_dataset(csv_path: Path) -> pd.DataFrame: # Load the dataset; reads the match-level csv
    """Load match-level dataset, keep chronological order."""
    df = pd.read_csv(csv_path, parse_dates=["tourney_date"]) # Keep chronological order; parses the date and sorts chronologically to prevent time leakage
    return df.sort_values("tourney_date").reset_index(drop=True)

def chronological_split(df: pd.DataFrame, frac: float = 0.7): # Split the dataset into train and test, BUT CHRONOLOGICALLY to prevent time leakage
    cut = int(len(df) * frac) # First 70% for train, other 30% for test
    return df.iloc[:cut].copy(), df.iloc[cut:].copy()

def expected_calibration_error(y, p, n_bins=10): # Measures how far probability predictions are from observed frequencies
    q = np.quantile(p, np.linspace(0, 1, n_bins + 1)) # Use quantile bins to 
    q[0], q[-1] = 0.0, 1.0
    idx = np.digitize(p, q, right=True) - 1
    ece = 0.0
    for b in range(n_bins):
        m = idx == b
        if m.any():
            ece += m.mean() * abs(p[m].mean() - y[m].mean()) # Computations to get the ECE
    return ece

def plot_calibration(y_true, p_pred, out_png: Path, title="Reliability"): # Reliability Curve, this functions plots it
    out_png.parent.mkdir(parents=True, exist_ok=True)
    prob_true, prob_pred = calibration_curve(y_true, p_pred, n_bins=10, strategy="quantile")
    plt.figure()
    plt.plot([0, 1], [0, 1], "--")
    plt.plot(prob_pred, prob_true, marker="o")
    plt.xlabel("Predicted prob (p1 wins)")
    plt.ylabel("Observed frequency")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(out_png, dpi=160)

# ---------- feature assembly ----------
def build_feature_columns(): # The baseline features, which are the deltas, are used here 
    # deltas (keep your baseline features)
    num_feats = ( 
        [f"delta_prev{k}_win_pct" for k in WINDOWS] +
        [f"delta_prev{k}_win_pct_surface" for k in WINDOWS] +
        ["delta_rank_at_match"]
    )
    # raw p1/p2 recent form & surface-specific form
    for k in WINDOWS: # our new features to add: p1/p2 recent form individually + surface-specific form
        num_feats += [
            f"p1_prev{k}_win_pct", f"p2_prev{k}_win_pct",
            f"p1_prev{k}_win_pct_surface", f"p2_prev{k}_win_pct_surface",
        ]
    # ranks for both players (not just the delta)
    num_feats += ["p1_rank_at_match", "p2_rank_at_match"]

    # categorical context (no leakage); will be converted to numerical values via one-hot encoding
    cat_feats = ["surface", "round"]

    return num_feats, cat_feats

def build_features_df(df: pd.DataFrame): # Build the dataframe for efficient storage of features
    # Return X as a dataframe
    num_feats, cat_feats = build_feature_columns()
    X = df[num_feats + cat_feats].copy()         # keep as DataFrame (names matter)
    y = df["y_p1_won"].astype(int).values
    return X, y, num_feats, cat_feats

# Model
def build_model_with_cats(num_feats, cat_feats, calibrator="sigmoid"):
    # numeric: impute neutral 0.0 (no prior advantage), then scale
    num_pipe = Pipeline([ # The pipeline for the model; imputer for undefined values + scalar to prevent outstanding effects of logistic regression
        ("imputer", SimpleImputer(strategy="constant", fill_value=0.0)),
        ("scaler", StandardScaler()),
    ])

    # categorical: one-hot; ensure dense output so lbfgs works
    # OneHotEncoder is used for the categoricals
    try:
        ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        # for older sklearn
        ohe = OneHotEncoder(handle_unknown="ignore", sparse=False)

    pre = ColumnTransformer( # Rotate through the columns with ColumnTransformer and perform impute + scale and the categorical columns through the one-hot encoding (so for each set of features)
        transformers=[
            ("num", num_pipe, num_feats),
            ("cat", ohe, cat_feats),
        ],
        remainder="drop"
    )

    base = Pipeline([ # Full pipeline; the column transformer + the logistic regression (L2 Regularization)
        ("prep", pre),
        ("logreg", LogisticRegression(max_iter=2000, C=1.0, solver="lbfgs")),
    ])

    model = CalibratedClassifierCV(base, method=calibrator, cv=3) # Probability calibration; 3-fold internal CV to go from scores to calibrated probabilities
    return model

# Evaluation (return the metrics)
def evaluate(model, X_train, y_train, X_test, y_test, feature_names_for_pi, plots_dir=Path("plots")):
    p_train = model.predict_proba(X_train)[:, 1]
    p_test  = model.predict_proba(X_test)[:, 1]

    print("\n== Metrics ==")
    print(f"Train AUC:  {roc_auc_score(y_train, p_train):.3f}")
    print(f"Test  AUC:  {roc_auc_score(y_test,  p_test):.3f}")
    print(f"Test  LogLoss: {log_loss(y_test, p_test):.3f}")
    print(f"Test  Brier:   {brier_score_loss(y_test, p_test):.3f}")
    print(f"Test  Acc@0.5: {accuracy_score(y_test, (p_test >= 0.5).astype(int)):.3f}")
    print(f"Test  ECE(10): {expected_calibration_error(y_test, p_test, 10):.3f}")

    # calibration plot
    plot_calibration(y_test, p_test, plots_dir / "calibration_curve_logistic_2.png", title="Reliability (rich features)")

    # Permutation importance w.r.t probability quality (log loss)
    print("\n== Permutation importance (test, scoring=neg_log_loss) ==")
    pi = permutation_importance(model, X_test, y_test, scoring="neg_log_loss",
                                n_repeats=20, random_state=0)
    order = np.argsort(-pi.importances_mean)
    for idx in order[:15]:  # print top 15 so it doesn’t get too long
        print(f"{feature_names_for_pi[idx]:35s}  mean={pi.importances_mean[idx]:.5f}  std={pi.importances_std[idx]:.5f}")

def save(model, out_path: Path, feature_names): # Save the model for future usage
    out_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "features": feature_names}, out_path)
    print(f"\nSaved model to: {out_path}")

# Command Line Interface; synced with imported libraries and proper arguments
def cli():
    ap = argparse.ArgumentParser(description="Train match-outcome model with richer features (raw p1/p2 + one-hots).")
    ap.add_argument("--data", type=Path, default=Path("match_level_2022_warmstart.csv"),
                    help="Path to match-level CSV for training/validation.")
    ap.add_argument("--out", type=Path, default=Path("models/match_logreg2.pkl"),
                    help="Where to save the fitted model.")
    ap.add_argument("--calibrator", choices=["sigmoid", "isotonic"], default="sigmoid",
                    help="Probability calibration method.")
    ap.add_argument("--train_frac", type=float, default=0.7,
                    help="Fraction of data (chronological) used for training.")
    args = ap.parse_args()

    df = load_dataset(args.data)
    train, test = chronological_split(df, frac=args.train_frac)

    X_train, y_train, num_feats, cat_feats = build_features_df(train)
    X_test,  y_test,  _,         _        = build_features_df(test)

    model = build_model_with_cats(num_feats, cat_feats, calibrator=args.calibrator)
    model.fit(X_train, y_train)

    # For PI we need the names in the same order we pass X_test columns to the model
    feats_for_pi = list(X_test.columns)

    evaluate(model, X_train, y_train, X_test, y_test, feats_for_pi)
    save(model, args.out, feats_for_pi)

    # small sample of predictions
    p = model.predict_proba(X_test.iloc[:5])[:, 1]
    print("\nExample predictions (p1 win prob) for first 5 test rows:")
    for i, prob in enumerate(p, 1):
        print(f"Row {i}: {prob:.3f}")

if __name__ == "__main__":
    cli()