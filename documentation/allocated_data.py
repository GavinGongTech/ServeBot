"""
== Metrics ==
Train AUC:  0.706 # Pick a match p1 actually won , and a match p1 lost, then model gives win a higher score about 70.5% of the time
Test  AUC:  0.705 # Same as the train, but for test 
Test  LogLoss: 0.628 # probability quantity; the i'm this percent sure this is correct
Test  Brier:   0.218 # Mean squared error of probabilities; loss; lower than 0.5; not bad
Test  Acc@0.5: 0.645 # More than half classified properly; not bad

== Permutation importance (test set) ==
delta_rank_at_match             mean=0.0645  std=0.0078 # Clearly delta_rank_at_match has the biggest impact
delta_prev20_win_pct            mean=0.0099  std=0.0097 # Small but important weights from these measures
delta_prev5_win_pct             mean=0.0067  std=0.0074
delta_prev10_win_pct            mean=-0.0001  std=0.0026
delta_prev5_win_pct_surface     mean=-0.0011  std=0.0050
delta_prev20_win_pct_surface    mean=-0.0019  std=0.0037
delta_prev10_win_pct_surface    mean=-0.0033  std=0.0095

Saved model to: models/match_logreg1.pkl

Example predictions (p1 win prob) for first 5 test rows:
Row 1: 0.439
Row 2: 0.622
Row 3: 0.563
Row 4: 0.604
Row 5: 0.643
"""


"""
Logistic Regression Model 2 Evaluation with Sigmoid
== Metrics ==
Train AUC:  0.713
Test  AUC:  0.691
Test  LogLoss: 0.640
Test  Brier:   0.224
Test  Acc@0.5: 0.635
Test  ECE(10): 0.055

== Permutation importance (test, scoring=neg_log_loss) ==
delta_rank_at_match                  mean=0.06385  std=0.00681
p2_prev20_win_pct                    mean=0.01497  std=0.00199
p2_prev10_win_pct                    mean=0.01257  std=0.00237
p1_prev10_win_pct                    mean=0.01028  std=0.00236
p1_prev10_win_pct_surface            mean=0.00885  std=0.00392
delta_prev20_win_pct                 mean=0.00647  std=0.00138
p2_prev5_win_pct                     mean=0.00591  std=0.00121
delta_prev10_win_pct_surface         mean=0.00362  std=0.00137
delta_prev5_win_pct                  mean=0.00206  std=0.00073
p2_prev5_win_pct_surface             mean=0.00185  std=0.00040
p1_prev5_win_pct_surface             mean=0.00178  std=0.00082
delta_prev5_win_pct_surface          mean=0.00126  std=0.00163
p1_prev20_win_pct                    mean=0.00051  std=0.00011
p1_prev20_win_pct_surface            mean=0.00034  std=0.00159
delta_prev20_win_pct_surface         mean=0.00019  std=0.00010

Saved model to: models/match_logreg2.pkl

Example predictions (p1 win prob) for first 5 test rows:
Row 1: 0.422
Row 2: 0.547
Row 3: 0.518
Row 4: 0.523
Row 5: 0.593
"""

"""
I evaluated the performance of the second logistic regression model with more rich features 
python model_generation/evaluate_model_for_logistic_2.py 
  --model models/match_logreg2.pkl 
  --data data/tennis_atp/match_level_2023_warmstart.csv
== OOS metrics ==
AUC   : 0.6797366267551038
LogLoss: 0.6473261743107178
Brier : 0.22737056920013426
Acc@.5: 0.6309444072337576
ECE(10): 0.03738625087172131
Saved plots/calibration_curve_oos_rich.png
"""

"""
For Step 3: Fine-Tuning the hyperparameters of the SECOND logistic regression Model; ran this code
python model_generation/tune_logistic_2.py \
  --train_csv data/tennis_atp/match_level_2022_warmstart.csv \
  --oos_csv  data/tennis_atp/ match_level_2023_warmstart.csv \
  --out models/match_logreg2_tuned_sig.pkl \
  --calibrator sigmoid
Post Results Here:

Best params: {'logreg__C': np.float64(0.1), 'logreg__l1_ratio': 1.0, 'logreg__penalty': 'elasticnet'} CV neg_log_loss: -0.62931895724162

== Train metrics == {'AUC': 0.7100702428546305, 'LogLoss': 0.6235550774914411, 'Brier': 0.21654360786238608, 'Acc': 0.655810764484059}
== 2023 OOS metrics == {'AUC': 0.6881186830619921, 'LogLoss': 0.6429367847852473, 'Brier': 0.2238599799162934, 'Acc': 0.6363027461486939}
Saved models/match_logreg2_tuned_sig.pkl

"""

"""
For Step 4, I tested my historical gradient-boosted machine learning model for analysis with this code
python model_generation/gradient_boosted_model.py \
  --train_csv data/tennis_atp/match_level_2022_warmstart.csv \
  --oos_csv   data/tennis_atp/match_level_2023_warmstart.csv \
  --out models/hgb_v1.pkl \
  --calibrator sigmoid 

Best params: {'hgb__l2_regularization': 0.0, 'hgb__learning_rate': 0.05, 'hgb__max_leaf_nodes': 15, 'hgb__min_samples_leaf': 50}

== Train == {'AUC': 0.7844073841049326, 'LogLoss': 0.5734861867122962, 'Brier': 0.19443608726520772, 'Acc': 0.7140898183064792}
== 2023 OOS == {'AUC': 0.6913619461911735, 'LogLoss': 0.6327560229494148, 'Brier': 0.22167633002457088, 'Acc': 0.6346282652377763}
Saved models/hgb_v1.pkl

python model_generation/evaluate_model_for_logistic_2.py \
  --model models/match_logreg2_tuned_sig.pkl \
  --data  data/tennis_atp/match_level_2023_warmstart.csv
== OOS metrics ==
AUC   : 0.6881186830619921
LogLoss: 0.6429367847852473
Brier : 0.2238599799162934
Acc@.5: 0.6363027461486939
ECE(10): 0.026360800168924885

python model_generation/evaluate_model_for_logistic_2.py \
  --model models/hgb_v1.pkl \
  --data  data/tennis_atp/match_level_2023_warmstart.csv
== OOS metrics ==
AUC   : 0.6913619461911735
LogLoss: 0.6327560229494148
Brier : 0.22167633002457088
Acc@.5: 0.6346282652377763
ECE(10): 0.024077453783479988

# Based on the two statistics, it seems the HGB model is slightly better. So we will use this one for now but save the others

Step 5:
python scripts/plot_player_confidence.py \
  --players "Botic van de Zandschulp" "Carlos Alcaraz"
  Or put some other players in order to get their specific confidence plots over time
"""

# Step 6: I first ran the script to finalize/freeze the hgb model I have chosen for now to evaluate performance
# Ran this code to freeze the environment.yml to keep the environment and its libraries secured
# conda env export --from-history > environment.yml; this makes the build reproducible on another machine
# TO REPRODUCE, RUN THIS ON YOUR MACHINE (installs all libraries and environment I used): conda env create -f environment.yml
# Make a markdown doc as well; it represents a one-page receipt of my frozen model so I can use it and reproduce it and others can pull from it and understand how to use it
# Finally, I attached a CLI script to make it easy for users to directly get probabilities a specific player wins against another specific player based on their relative confidence levels
