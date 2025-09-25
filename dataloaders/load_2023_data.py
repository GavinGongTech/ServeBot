from pathlib import Path # Simple imported libraries
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data" / "tennis_atp"
WINDOWS = [5, 10, 20] # Rolling windows; last 5, 10, and 20 matches

USECOLS = [
    "tourney_id","tourney_name","surface","tourney_level","draw_size",
    "tourney_date","match_num","round","best_of",
    "winner_id","winner_name","winner_rank","winner_rank_points",
    "loser_id","loser_name","loser_rank","loser_rank_points"
]

def load_matches(years): # This function loads the raw matches
    dfs = [] # We only build the use columns to save storage; 
    for y in years:
        f = DATA_DIR / f"atp_matches_{y}.csv"
        if not f.exists():
            raise FileNotFoundError(f"Missing: {f}")
        df = pd.read_csv(f, usecols=USECOLS, low_memory=False)
        df["tourney_date"] = pd.to_datetime(df["tourney_date"].astype(str), format="%Y%m%d", errors="coerce")
        dfs.append(df)
    return pd.concat(dfs, ignore_index=True).dropna(subset=["tourney_date"])

def make_long(matches): # Just some basic formatting; format the winner and loser rows
    # one row per player-match
    w = matches.rename(columns={
        "winner_id":"player_id","winner_name":"player_name","winner_rank":"rank_at_match","winner_rank_points":"rank_pts",
        "loser_id":"opponent_id","loser_name":"opponent_name"
    }); w["result"] = 1
    l = matches.rename(columns={
        "loser_id":"player_id","loser_name":"player_name","loser_rank":"rank_at_match","loser_rank_points":"rank_pts",
        "winner_id":"opponent_id","winner_name":"opponent_name"
    }); l["result"] = 0
    keep = ["tourney_id","tourney_name","surface","tourney_level","draw_size","tourney_date","match_num","round","best_of",
            "player_id","player_name","opponent_id","opponent_name","rank_at_match","rank_pts","result"]
    long = pd.concat([w[keep], l[keep]], ignore_index=True)
    return long.sort_values(["player_id","tourney_date","tourney_id","match_num"]).reset_index(drop=True)

def add_recent_form(long): # Add recent-form features
    for k in WINDOWS:
        g = long.groupby("player_id")["result"] # Shift 1 to prevent leakage and go in chronological order
        long[f"prev{k}_win_pct"] = g.shift(1).rolling(k, min_periods=1).mean() # Rolling mean of past k matches
        long[f"prev{k}_matches"] = g.shift(1).rolling(k, min_periods=1).count() # Rolling number of previous k matches
        long[f"has_full_prev{k}"] = (long[f"prev{k}_matches"] >= k).astype(int)
        gs = long.groupby(["player_id","surface"])["result"]
        long[f"prev{k}_win_pct_surface"] = gs.shift(1).rolling(k, min_periods=1).mean()
    return long

def build_player_df(target_year: int, warm_years=(2021, 2022)): # Build the dataframe, 
    matches = load_matches((*warm_years, target_year)) # Load the warm years + the target year for our analysis
    long = add_recent_form(make_long(matches)) # Add the rolling features and warm start data
    out = long[long["tourney_date"].dt.year == target_year].copy() # only keep matches in the target year
    cols = [
        "tourney_date","tourney_id","tourney_name","surface","tourney_level","draw_size","round","best_of","match_num",
        "player_id","player_name","opponent_id","opponent_name","rank_at_match","rank_pts","result"
    ] # Get the desired columns, and then sort and return the 2023 player-level frame
    for k in WINDOWS:
        cols += [f"prev{k}_win_pct", f"prev{k}_matches", f"has_full_prev{k}", f"prev{k}_win_pct_surface"]
    return out.sort_values(["tourney_date","player_id"])[cols].reset_index(drop=True)

def build_match_df(player_df): # Build the match dataframe; lots of processing that we can go into detail on
    key = ["tourney_id","tourney_date","match_num","round","surface"]
    a = player_df.rename(columns={c: f"p1_{c}" for c in player_df.columns if c not in key}).copy()
    b = player_df.rename(columns={c: f"p2_{c}" for c in player_df.columns if c not in key}).copy()
    a[key] = player_df[key]; b[key] = player_df[key]
    merged = a.merge(b, on=key)
    merged = merged[merged["p1_player_id"] < merged["p2_player_id"]].copy()
    merged["y_p1_won"] = (merged["p1_result"] == 1).astype(int)
    for k in WINDOWS:
        merged[f"delta_prev{k}_win_pct"] = merged[f"p1_prev{k}_win_pct"] - merged[f"p2_prev{k}_win_pct"]
        merged[f"delta_prev{k}_win_pct_surface"] = merged[f"p1_prev{k}_win_pct_surface"] - merged[f"p2_prev{k}_win_pct_surface"]
    merged["delta_rank_at_match"] = merged["p1_rank_at_match"] - merged["p2_rank_at_match"]
    keep = key + ["p1_player_id","p1_player_name","p2_player_id","p2_player_name",
                  "p1_rank_at_match","p2_rank_at_match","y_p1_won"]
    for k in WINDOWS:
        keep += [f"p1_prev{k}_win_pct", f"p2_prev{k}_win_pct",
                 f"p1_prev{k}_win_pct_surface", f"p2_prev{k}_win_pct_surface",
                 f"delta_prev{k}_win_pct", f"delta_prev{k}_win_pct_surface"]
    keep += ["delta_rank_at_match"]
    return merged[keep].sort_values(key).reset_index(drop=True)

if __name__ == "__main__": # Entry and output point; takes in the csv path and writes output to the player-level and match-level datasets
    year = 2023
    pf = build_player_df(year)
    pf.to_csv(f"player_form_{year}_warmstart.csv", index=False)
    mf = build_match_df(pf)
    mf.to_csv(f"match_level_{year}_warmstart.csv", index=False)
    print(f"Wrote player_form_{year}_warmstart.csv and match_level_{year}_warmstart.csv")