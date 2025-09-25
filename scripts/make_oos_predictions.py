from pathlib import Path # Part of the fifth step; trying to produce a per-match predictions CSV; good base, helps to reach the second objective of model creation
import joblib, pandas as pd

MODEL = Path("models/hgb_v1.pkl")   # We chose the hgb model because it performed the best on the data we sampled so far
DATA  = Path("data/tennis_atp/match_level_2023_warmstart.csv")
OUT   = Path("outputs/oos_predictions_2023_hgb.csv")

OUT.parent.mkdir(parents=True, exist_ok=True)

bundle = joblib.load(MODEL)
model, feats = bundle["model"], bundle["features"]

df = pd.read_csv(DATA, parse_dates=["tourney_date"]).sort_values("tourney_date")
p  = model.predict_proba(df[feats])[:,1]

# In the per-match csv, we will obtain date, p1_player name, p2_player name, true outcome (who won), and calibrated probability (what I generated from the model)

out = df[["tourney_date","p1_player_name","p2_player_name","y_p1_won"]].copy()
out["p_p1_win"] = p
out.to_csv(OUT, index=False)
print("Saved", OUT)