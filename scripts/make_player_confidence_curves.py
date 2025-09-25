# This code snippet is part 2 of step 5: I use the script to convert match-level probabilities into confidence player-level series; confidence curve plots for greater interpretability
# Helps to achieve the first objective of obtaining a player confidence quantifier
# The EMA implementation smoothes volatility and can highlight trends observable to human eye
# Can derive opponent-neutral confidence for next steps

from pathlib import Path
import joblib, pandas as pd

MODEL = Path("models/hgb_v1.pkl")
DATA  = Path("data/tennis_atp/match_level_2023_warmstart.csv")
OUT   = Path("outputs/player_confidence_ema_2023.csv")

bundle = joblib.load(MODEL)
model, feats = bundle["model"], bundle["features"]

df = pd.read_csv(DATA, parse_dates=["tourney_date"]).sort_values("tourney_date")
p1 = model.predict_proba(df[feats])[:,1]
p2 = 1.0 - p1

# Builds the datatable, and then uses an exponentially weighted moving average per player; EMA

a = pd.DataFrame({
    "tourney_date": df["tourney_date"],
    "player_id": df["p1_player_id"], "player_name": df["p1_player_name"],
    "opp_id": df["p2_player_id"], "opp_name": df["p2_player_name"],
    "p_win": p1
})
b = pd.DataFrame({
    "tourney_date": df["tourney_date"],
    "player_id": df["p2_player_id"], "player_name": df["p2_player_name"],
    "opp_id": df["p1_player_id"], "opp_name": df["p1_player_name"],
    "p_win": p2
})
long = pd.concat([a,b], ignore_index=True).sort_values(["player_id","tourney_date"])
# smooth confidence curve
long["conf_ema"] = long.groupby("player_id", group_keys=False)["p_win"].apply(lambda s: s.ewm(alpha=0.2).mean())

OUT.parent.mkdir(parents=True, exist_ok=True)
long.to_csv(OUT, index=False)
print("Saved", OUT)