# final_hgb_model_for_now

**Goal:** calibrated probability that player 1 wins an ATP match (confidence score).

## Data
- Train: 2022 match-level (warm-started from 2021) — `match_level_2022_warmstart.csv`
- OOS Eval: 2023 match-level — `match_level_2023_warmstart.csv`
- Source: Jeff Sackmann ATP matches (processed by our builder)

## Features
- Deltas: delta_prev{5,10,20}_win_pct, delta_prev{5,10,20}_win_pct_surface, delta_rank_at_match
- Raw form: p1/p2 prev{5,10,20} win pct (+ surface-specific)
- Context: one-hot surface, round
- Imputation: constant 0 + missing indicators
- Based on performance and time, will add more plausible features with impact

## Model
- **HistGradientBoostingClassifier** + **CalibratedClassifierCV(method=sigmoid, cv=3)**
- Random seed: 0
- Went through multiple models; a logistic regression model with limited features and sigmoid/isotonic, a logistic regression model with more features and sigmoid/isotonic, a fine_tuned model implementing grid search and time-series-split, and our improved one: the historical gradient-boosted model 

## 2023 OOS metrics
- AUC: 0.6913619461911735
- LogLoss: 0.6327560229494148
- Brier: 0.22167633002457088
- ECE(10): 0.024077453783479988
- Acc@0.5: 0.6346282652377763

## Files
- Model: `models/final_hgb_model_for_now.pkl`
- Env: `environment.yml`
- Training script: `model_generation/finalize_model_for_freeze.py` + arguments
- Feature builder: `initial_model.py` / `data_loader.py`

## Usage
See `scripts/user_inference_CLI.py` for CLI inference on a row from a match-level CSV.
Will give the probability a player wins against another based on their confidence levels. 