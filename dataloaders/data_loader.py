# Use a Rolling Window in order to take matches played by a player in a specific timeframe and incorporate this into data analysis

# Data Parameters: 
# tourney_id,tourney_name,surface,draw_size,tourney_level,tourney_date,match_num,winner_id,winner_seed,winner_entry,winner_name,winner_hand,winner_ht,winner_ioc,winner_age,loser_i
# There seem to be 16 different features here

# We will be using tourney_date, winner_id/loser_id, winner/loser rank, 
# What we do not want to use to avoid data leaking: score, minutes, w_ace/l_ace, w_df/l_df, w_bpSaved/l_bpSaved, w_1stIn, w_1stWon, w_2ndWon,

# Initial: We only focus on the matches played in 2022 (because this is Botic van de Zandschulp's prime year)
# We also use a warm start for our model: we take some stuff from 2021-2022 so that early-year matches have something to work with
# Wrote two files:
# match_level_2022_warmstart.csv and player_form_2022_warmstart.csv; 
# match_level_2022_warmstart.csv: Does Recent Form Predict Whether a Player Wins their Next Match? 
# Useful for training a match-level classifier

# I also create an environment.yml file for easy reproducibility and shareability
import pandas as pd
from pathlib import Path


# Always look in the project's data/tennis_atp folder (next to this script)
PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data" / "tennis_atp"

WINDOWS = [5, 10, 20]

USECOLS = [
    "tourney_id","tourney_name","surface","tourney_level","draw_size",
    "tourney_date","match_num","round","best_of",
    "winner_id","winner_name","winner_rank","winner_rank_points",
    "loser_id","loser_name","loser_rank","loser_rank_points"
]

def load_matches():
    import pandas as pd
    USECOLS = [
        "tourney_id","tourney_name","surface","tourney_level","draw_size",
        "tourney_date","match_num","round","best_of",
        "winner_id","winner_name","winner_rank","winner_rank_points",
        "loser_id","loser_name","loser_rank","loser_rank_points",
    ]
    print("Looking for CSVs in:", DATA_DIR)  # sanity check
    dfs = []
    for y in (2021, 2022):
        f = DATA_DIR / f"atp_matches_{y}.csv"
        if not f.exists():
            raise FileNotFoundError(f"Expected file not found: {f}")
        df = pd.read_csv(f, usecols=USECOLS, low_memory=False)
        df["tourney_date"] = pd.to_datetime(df["tourney_date"].astype(str), format="%Y%m%d", errors="coerce")
        dfs.append(df)
    return pd.concat(dfs, ignore_index=True).dropna(subset=["tourney_date"])

def make_long(matches):
    w = matches.rename(columns={
        "winner_id":"player_id","winner_name":"player_name","winner_rank":"rank_at_match","winner_rank_points":"rank_pts",
        "loser_id":"opponent_id","loser_name":"opponent_name"
    })
    w["result"] = 1

    l = matches.rename(columns={
        "loser_id":"player_id","loser_name":"player_name","loser_rank":"rank_at_match","loser_rank_points":"rank_pts",
        "winner_id":"opponent_id","winner_name":"opponent_name"
    })
    l["result"] = 0

    keep = ["tourney_id","tourney_name","surface","tourney_level","draw_size","tourney_date","match_num","round","best_of",
            "player_id","player_name","opponent_id","opponent_name","rank_at_match","rank_pts","result"]
    long = pd.concat([w[keep], l[keep]], ignore_index=True)
    long = long.sort_values(["player_id","tourney_date","tourney_id","match_num"]).reset_index(drop=True)
    return long

def add_recent_form(long, windows):
    for k in windows:
        g = long.groupby("player_id")["result"]
        long[f"prev{k}_win_pct"] = g.shift(1).rolling(k, min_periods=1).mean()
        long[f"prev{k}_matches"] = g.shift(1).rolling(k, min_periods=1).count()
        long[f"has_full_prev{k}"] = (long[f"prev{k}_matches"] >= k).astype(int)

        gs = long.groupby(["player_id","surface"])["result"]
        long[f"prev{k}_win_pct_surface"] = gs.shift(1).rolling(k, min_periods=1).mean()
    return long

def build_player_dataset():
    matches = load_matches()
    long = make_long(matches)
    long = add_recent_form(long, WINDOWS)
    out = (long[long["tourney_date"].dt.year == 2022]
           .sort_values(["tourney_date","player_id"])
           .reset_index(drop=True))
    cols = [
        "tourney_date","tourney_id","tourney_name","surface","tourney_level","draw_size","round","best_of",
        "match_num", "player_id","player_name","opponent_id","opponent_name","rank_at_match","rank_pts","result"
    ]
    for k in WINDOWS:
        cols += [f"prev{k}_win_pct", f"prev{k}_matches", f"has_full_prev{k}", f"prev{k}_win_pct_surface"]
    out = out[cols]
    out.to_csv("player_form_2022_warmstart.csv", index=False)
    return out

# --- Optional: match-level dataset (both players' features + feature deltas) ---
def build_match_dataset(player_df):
    # key to identify a match
    key = ["tourney_id","tourney_date","match_num","round","surface"]
    # left: call the player with the *smaller* player_id 'p1' for a stable ordering
    a = player_df.copy()
    b = player_df.copy()
    # rename columns to p1_/p2_
    a = a.rename(columns={c: f"p1_{c}" for c in a.columns if c not in key})
    b = b.rename(columns={c: f"p2_{c}" for c in b.columns if c not in key})
    a[key] = player_df[key]
    b[key] = player_df[key]

    # self-join rows from the same match where p1 is the lexicographically smaller id
    merged = a.merge(b, on=key)
    merged = merged[merged["p1_player_id"] < merged["p2_player_id"]].copy()

    # keep a single ground-truth label: did p1 win?
    # (Find the row where p1_player_id == winner for that match; use result from that row.)
    # In our per-player table, result==1 exactly when that player won the match.
    # Build y = 1 if p1_result==1 OR p2_result==0 for the same match (equivalent).
    merged["y_p1_won"] = (merged["p1_result"] == 1).astype(int)

    # feature deltas: p1 minus p2 (symmetry helps models)
    for k in WINDOWS:
        merged[f"delta_prev{k}_win_pct"] = merged[f"p1_prev{k}_win_pct"] - merged[f"p2_prev{k}_win_pct"]
        merged[f"delta_prev{k}_win_pct_surface"] = merged[f"p1_prev{k}_win_pct_surface"] - merged[f"p2_prev{k}_win_pct_surface"]
        merged[f"delta_rank_at_match"] = merged["p1_rank_at_match"] - merged["p2_rank_at_match"]

    # choose tidy columns
    keep = key + [
        "p1_player_id","p1_player_name","p2_player_id","p2_player_name",
        "p1_rank_at_match","p2_rank_at_match","y_p1_won"
    ]
    for k in WINDOWS:
        keep += [f"p1_prev{k}_win_pct", f"p2_prev{k}_win_pct",
                 f"p1_prev{k}_win_pct_surface", f"p2_prev{k}_win_pct_surface",
                 f"delta_prev{k}_win_pct", f"delta_prev{k}_win_pct_surface"]
    keep += ["delta_rank_at_match"]

    match_df = merged[keep].sort_values(key).reset_index(drop=True)
    match_df.to_csv("match_level_2022_warmstart.csv", index=False)
    return match_df

if __name__ == "__main__":
    player_df = build_player_dataset()
    _ = build_match_dataset(player_df)
    print("Wrote player_form_2022_warmstart.csv and match_level_2022_warmstart.csv")