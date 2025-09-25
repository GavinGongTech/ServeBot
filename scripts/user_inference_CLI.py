# Users can run this script to directly achieve the functionality of my model:
# To ultimate get the probability that a player wins a match against another player based on their objective confidence levels
# Any feedback or suggestions can be emailed to gyg2009@nyu.edu or gyg2009@access.cims.nyu.edu

# To run, please run with these arguments:
"""
python scripts/user_inference_CLI.py
--model models/final_hgb_model_for_now.pkl 
--data data/tennis_atp/match_level_2023_warmstart.csv 
--p1 "Player 1 (must exist and have played in the year 2023)"
--p2 "Player 2 (must exist and have played in the year 2023)"
"""

from pathlib import Path
import argparse, joblib, pandas as pd, sys

def find_row(df, p1, p2, date=None):
    mask = (
        ((df["p1_player_name"].str.lower()==p1.lower()) & (df["p2_player_name"].str.lower()==p2.lower())) |
        ((df["p1_player_name"].str.lower()==p2.lower()) & (df["p2_player_name"].str.lower()==p1.lower()))
    )
    sub = df[mask].sort_values("tourney_date")
    if date is not None:
        sub = sub[sub["tourney_date"]==pd.to_datetime(date)]
    if sub.empty: return None
    return sub.iloc[-1]  # latest match by date (or the exact date if passed)

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Predict p1 win prob for a specific match row.")
    ap.add_argument("--model", type=Path, default=Path("models/match_confidence_v1.pkl"))
    ap.add_argument("--data",  type=Path, required=True, help="match_level_YYYY_warmstart.csv")
    ap.add_argument("--p1", required=True)
    ap.add_argument("--p2", required=True)
    ap.add_argument("--date", help="YYYY-MM-DD (optional exact match)")
    args = ap.parse_args()

    bundle = joblib.load(args.model)
    model, feats = bundle["model"], bundle["features"]

    df = pd.read_csv(args.data, parse_dates=["tourney_date"]).sort_values("tourney_date")
    row = find_row(df, args.p1, args.p2, args.date)
    if row is None:
        sys.exit("Could not find a row for that matchup/date in the CSV.")

    X = row[feats].to_frame().T  # 1-row DataFrame
    p1_prob = model.predict_proba(X)[:,1][0]

    # If CSV has players flipped relative to args, invert prob
    flipped = row["p1_player_name"].lower() != args.p1.lower()
    if flipped:
        p1_prob = 1.0 - p1_prob

    print(f"{args.p1} vs {args.p2} on {row['tourney_date'].date()} → p({args.p1} wins) = {p1_prob:.3f}")