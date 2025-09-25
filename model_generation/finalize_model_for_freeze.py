from pathlib import Path
import argparse, joblib, pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier

# Remember that we chose the HGB v1 model because it performed the best out of all the models that we chose; therefore we go with this one

WINDOWS = [5,10,20]

def features():
    num = [*(f"delta_prev{k}_win_pct" for k in WINDOWS),
           *(f"delta_prev{k}_win_pct_surface" for k in WINDOWS),
           "delta_rank_at_match"]
    for k in WINDOWS:
        num += [f"p1_prev{k}_win_pct", f"p2_prev{k}_win_pct",
                f"p1_prev{k}_win_pct_surface", f"p2_prev{k}_win_pct_surface"]
    num += ["p1_rank_at_match","p2_rank_at_match"]
    cat = ["surface","round"]
    return num, cat

def preprocessor(num, cat):
    num_imp = SimpleImputer(strategy="constant", fill_value=0.0, add_indicator=True)
    try:
        ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        ohe = OneHotEncoder(handle_unknown="ignore", sparse=False)
    return ColumnTransformer([("num", num_imp, num), ("cat", ohe, cat)])

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Refit final HGB model on all pre-OOS data.")
    ap.add_argument("--train_csv", type=Path, default=Path("data/tennis_atp/match_level_2022_warmstart.csv"))
    ap.add_argument("--out",       type=Path, default=Path("models/match_confidence_v1.pkl"))
    args = ap.parse_args()

    df = pd.read_csv(args.train_csv, parse_dates=["tourney_date"]).sort_values("tourney_date")
    num, cat = features()
    X, y = df[num+cat], df["y_p1_won"].astype(int).values

    pre = preprocessor(num, cat)
    base = Pipeline([
        ("prep", pre),
        ("hgb", HistGradientBoostingClassifier(
            learning_rate=0.05, max_leaf_nodes=31,
            min_samples_leaf=20, l2_regularization=0.1,
            early_stopping=True, validation_fraction=0.1,
            random_state=0))
    ])
    # Freeze the model I calibrated
    model = CalibratedClassifierCV(base, method="sigmoid", cv=3)
    model.fit(X, y)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "features": list(X.columns)}, args.out)
    print("Saved", args.out)