# Part 3 of step 5; uses the make_player_confidence_curves.py to create a line plot of confidence over time for any players we choose 
# This is useful for the first objective visualization, analyzing individual player confidence over time in matches

from pathlib import Path
import argparse, pandas as pd, matplotlib.pyplot as plt

ap = argparse.ArgumentParser()
ap.add_argument("--curves_csv", type=Path, default=Path("outputs/player_confidence_ema_2023.csv"))
ap.add_argument("--players", nargs="+", required=True, help='Player names, e.g. "Botic van de Zandschulp" "Carlos Alcaraz"')
ap.add_argument("--outdir", type=Path, default=Path("outputs/plots"))
args = ap.parse_args()

df = pd.read_csv(args.curves_csv, parse_dates=["tourney_date"])
args.outdir.mkdir(parents=True, exist_ok=True)

for name in args.players:
    sub = df[df["player_name"].str.lower()==name.lower()].sort_values("tourney_date")
    if sub.empty:
        print(f"Skipping: {name} (no rows)")
        continue
    plt.figure()
    plt.plot(sub["tourney_date"], sub["conf_ema"], marker="o")
    plt.ylim(0,1); plt.ylabel("Confidence (EMA of p(win))"); plt.xlabel("Date")
    plt.title(f"{name} — Confidence (2023)")
    fout = args.outdir / f"confidence_{name.replace(' ','_')}_2023.png"
    plt.tight_layout(); plt.savefig(fout, dpi=150)
    print("Saved", fout)