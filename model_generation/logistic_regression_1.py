# My initial model: a logistic regression model to help identify 
# Predicts y_p1_won from recent data features (previous matches)
# Why we chose the logistic regression model:
# 1. Gives direction and strength of correlation (coefficients)
# 2. Gives probabilities, more tailored towards our initial analysis
# We can avoid overfitting with regularization (L2 regularization)
# Calibration can help us attain a confidence score
# Can interpret logistic regression to find relationship between the recent delta metrics and prob of winning today

# Run 1: Issue with NaN errors; undefined errors because some players did not have prior histories before a match; 
# Fix: I used an imputer in the pipeline before the scalar that treats cases of no prior info as a default 0 advantage instead of undefined

# The Model Produced: match_logreg1.pkl
# Baseline Results:

from pathlib import Path # Gives OS-independent file paths
import argparse # parse the --data and --out command line flags 
import joblib # saves/loads the trained model to disk
import numpy as np # Basic functional library that EVERYONE uses
import pandas as pd # Same with pandas; great for organizing data and creating dataframes
from sklearn.impute import SimpleImputer # Fix 1: Add that simple imputer 
from sklearn.calibration import calibration_curve # Reliability curve to be used to optimize the 
import matplotlib.pyplot as plt # Matplotlib; should be intuitive what functions this serves
from sklearn.pipeline import Pipeline # The Pipeline will chain the preprocessing to the model; does the .fit(), .proba/.predict, and calibration/validation together 
from sklearn.preprocessing import StandardScaler # Standard scaling; scaling to z-scores, preventing features with larger ranges from dominating the model's outcome
from sklearn.linear_model import LogisticRegression # Our classifier! Will most likely change but mark this as our initial analysis
from sklearn.calibration import CalibratedClassifierCV # Calibrates probabilities; learns mapping from the raw scores to well-calibrated probabilities; see build_model for better description of how the calibration works under the hood
from sklearn.metrics import roc_auc_score, log_loss, accuracy_score, brier_score_loss
# All metrics for evaluation; auc is ranking quality, and prob. random positive is ranked above random negative; log_loss(cross entropy) important for probability quality; Brier Score which is mean squared error of probabilities, and Accuracy which is a threshold
from sklearn.inspection import permutation_importance # model agnostic feature importance
# Useful on side; measures how important a feature matters for a specific metric; 

WINDOWS = [5, 10, 20]  # Sliding window approach; take 5 most recent matches, 10 most recent matches, 20 most recent matches, etc. 

def load_dataset(csv_path: Path) -> pd.DataFrame: # Loads in the csv with the data we need for analysis
    """Load the match-level dataset and parse dates."""
    df = pd.read_csv(csv_path, parse_dates=["tourney_date"]) # We take the tourney date column to help us create the sequence of tournaments; establish time
    # Basic checks; data provides delta features which are useful because they provide stats on previous performance; directly related to our analysis
    # We take y_p1_won as the target/label in our dataset which we try to predict; 
    # Right now, our model only takes three parameters for prediction; delta_prev_win_pct, delta_prev_win_pct on specific surface, and delta_rank; all delta measures are adaptable into previous times
    needed = {"y_p1_won"} | {f"delta_prev{k}_win_pct" for k in WINDOWS} \
             | {f"delta_prev{k}_win_pct_surface" for k in WINDOWS} \
             | {"delta_rank_at_match"}
    missing = needed - set(df.columns)
    if missing:
        raise ValueError(f"Missing expected columns: {missing}")
    return df.sort_values("tourney_date").reset_index(drop=True)
# We need to sort chronologically to prevent time-leakage in our data; we need our data to be in correct order :)

def chronological_split(df: pd.DataFrame, frac: float = 0.7): # This function splits our data into training and test sets; 
    # Note: the split is not RANDOM. We take the first 70% of entries as train and the last 30% as test; try to avoid time leakage
    """Time-based train/test split to avoid leakage."""
    cut = int(len(df) * frac)
    train = df.iloc[:cut].copy()
    test  = df.iloc[cut:].copy()
    return train, test

def build_features(df: pd.DataFrame): # For efficient data storage and extraction, we create a feature matrix storing the three features. Also create a column matrix for the predicted value
    """Assemble the feature matrix X and label y."""
    feats = (
        [f"delta_prev{k}_win_pct" for k in WINDOWS] +
        [f"delta_prev{k}_win_pct_surface" for k in WINDOWS] +
        ["delta_rank_at_match"]
    )
    X = df[feats].astype(float).values
    y = df["y_p1_won"].astype(int).values
    return X, y, feats

def build_model(): # Build model pipeline
    base = Pipeline([
        ("imputer", SimpleImputer(strategy="constant", fill_value=0.0)), # Fix 1: insert the imputer to account for edge case of NaN values
        ("scaler", StandardScaler()), # Scale each feature to standardized measures; mean of 0 and standard deviation of 1; helps with logistic regression
        ("logreg", LogisticRegression(max_iter=2000, C=1.0, solver="lbfgs")) # C = 1.0 instantiates L2-regularization
    ])
    model = CalibratedClassifierCV(base, method="sigmoid", cv=3) # Improve quality of probabilities with probability calibration; should 
    # Wrap the scaling and regression model together
    # Also splits the training set into three folds; basically creates a validation set for the 1/3 set aside, and fits base model on the other 2/3, to avoid overfitting
    # We use the sigmoid function; performs Platt Scaling; fits a tiny logistic regression on the base scores; 
    return model

def evaluate(model, X_train, y_train, X_test, y_test, feature_names): # pipeline to evaluate the performance of this model
    """Print common metrics and permutation importance on the test set."""
    p_train = model.predict_proba(X_train)[:, 1]
    p_test  = model.predict_proba(X_test)[:, 1]

    print("\n== Metrics ==") # Get the evaluation metrics 
    print(f"Train AUC:  {roc_auc_score(y_train, p_train):.3f}")
    print(f"Test  AUC:  {roc_auc_score(y_test,  p_test):.3f}")
    print(f"Test  LogLoss: {log_loss(y_test, p_test):.3f}")
    print(f"Test  Brier:   {brier_score_loss(y_test, p_test):.3f}")
    print(f"Test  Acc@0.5: {accuracy_score(y_test, (p_test >= 0.5).astype(int)):.3f}")

    # Permutation importance (model-agnostic) to see which features matter most
    print("\n== Permutation importance (test set) ==")
    # Use a small n_repeats to keep it fast; increase if you want stabler estimates.
    pi = permutation_importance(model, X_test, y_test, n_repeats=10, random_state=0)
    order = np.argsort(-pi.importances_mean)
    for idx in order:
        print(f"{feature_names[idx]:30s}  mean={pi.importances_mean[idx]:.4f}  std={pi.importances_std[idx]:.4f}")

def plot_calibration(y_true, p_pred, outdir="plots", title="calibration_curve"):
    # For our reliability curve, whenever we are on the diagonal, then we have perfect calibration
    # Under the diagonal, overconfident
    # Over the diagonal, underconfident
    Path(outdir).mkdir(parents=True, exist_ok=True)
    prob_true, prob_pred = calibration_curve(y_true, p_pred, n_bins=10, strategy="quantile")
    plt.figure()
    plt.plot([0,1],[0,1],"--")
    plt.plot(prob_pred, prob_true, marker="o") # Predicted probability, true probability
    plt.xlabel("Predicted prob (p1 wins)") 
    plt.ylabel("Observed frequency")
    plt.title("Reliability (test)")
    plt.tight_layout()
    plt.savefig(Path(outdir)/f"{title}.png", dpi=160)

def save(model, out_path: Path, feature_names): # Save the trained model for future usage 
    out_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "features": feature_names}, out_path)
    print(f"\nSaved model to: {out_path}")

def cli(): # Command-line interface
    ap = argparse.ArgumentParser(description="Train match-outcome model from recent-form deltas.")
    ap.add_argument("--data", type=Path, default=Path("match_level_2022_warmstart.csv"),
                    help="Path to match-level CSV.") # path to the csv (right now is the one I generated)
    ap.add_argument("--out", type=Path, default=Path("models/match_logreg1.pkl"),
                    help="Where to save the fitted model.") # out path, so where the model should be saved
    args = ap.parse_args()

    df = load_dataset(args.data) # We load the dataset here
    train, test = chronological_split(df, frac=0.7) # The code that splits the dataset

    X_train, y_train, feats = build_features(train) # Create the feature matrix and the test matrix
    X_test,  y_test,  _    = build_features(test)

    model = build_model() # Build model, get the calibrated logistic regression model
    model.fit(X_train, y_train) # Fit the model to the data we have right now

    evaluate(model, X_train, y_train, X_test, y_test, feats) # Evaluate performance of model
    save(model, args.out, feats) # Save model to disk

    p_test = model.predict_proba(X_test)[:,1] # Update 1: The list of probabilities
    plot_calibration(y_test, p_test) # Calibration/reliability plot

    # Example: predict the first 5 test matches
    p = model.predict_proba(X_test[:5])[:, 1]
    print("\nExample predictions (p1 win prob) for first 5 test rows:")
    for i, prob in enumerate(p, 1):
        print(f"Row {i}: {prob:.3f}")

if __name__ == "__main__":
    cli()