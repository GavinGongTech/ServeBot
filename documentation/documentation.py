# My initial belief is that 
# Two Objectives to Fulfill
# 1. Quantify confidence, and how to quantify confidence for individual players
# 2. Use these confidence quantifiers to predict the probability a player wins a specific match in the future

# Recent Form/Match Play and Win-loss is affiliated with confidence; I take the win-loss records of players and try to establish some relationship from this
# experience is heavily correlated with confidence. 
# Also if they had to play qualifying or futures to get to the main stage (therefore give some edge to qualifiers, maybe less to wildcards)
# The Big Question: Can confidence be used to predict who will win in a match prior to the match's commencement
# YAML File: The configuration file is there for employment and efficient installation of packages to the tennis_confidence environment

# First Model: logistic_regression_1.py
# First model that we have right now; calibrated ogistic regression model for now; uses recent delta metrics to predict probability of winning now
# First Run Metrics:
# Next Step: Add a calibration/reliability curve to my initial logistic regression model
# Calibration curve saved; actually seems that my predicted confidence actually tracks the observed win rate relatively well!
# Good; now we go with test 1, and we run on unforeseen test data to evaluate performance; we can then wire up a tiny inference path
# I used 2022 data with a warmstart from 2021; so I will try my model on the year 2023
# We need to expand from 'held-out' evaluations to out-of-sample evaluation
# So now I used the 2023 dataset, and ran the same steps to get the warmstart features and also format the features; then ran evaluation
# And I got another calibration curve as well as the unforseen test metrics; not bad for the metrics
# Next step is to either expand to the 2024 dataset, or to start running evaluations on individual players like Botic van de Zandschulp
# I want to toggle and see which model is better; the logistic model that uses the sigmoid method or the one that uses the isotonic method
# Take the model that gives a lower logistic loss; Brier on the year 2023
# Found that the two measures of LogLoss, Brier, and ECEs were relatively simple; for simplicity went with the Sigmoid Function

# Second Model: logistic_regression_2.py
# Next step: Add an extra subset of features to our model without preventing data leaks
# I will add the raw forms of player 1 and player 2 alongside their deltas 
# Raw Forms are represented by the data columns that we will include
# These are to help mark each player's recent form as well as the context of the match (surface, round)
# Instead of taking difference, we take individual player probability of winning
# We will also take into account rank; being #1 vs. #10 is arguably different than #51 vs. #60, and deltas don't represent this well enough
# Players perform differently by surface, and also the round differs (extra points, increased pressure)
# I implement surface and round differing via one-hot encoding to prevent data leakage
# So, what did we get from the code?
# Analysis revealed the two plots; both showed less accuracy compared to the first plots
# We want to make this better

# The next step: we try to perform some hyperparameter fine-tuning now; we will perform time-aware hyperparameter tuning
# I modify the second logistic regression model to perform time series split 
# The two main machine learning concepts implemented here are Grid Search and Time Series Split
# Grid search will try all combinations of the hyperparameters to find the one that best optimizes the loss (mimimizes)
# The Time Series Split will represent our validation scheme used during training to pick the best configuration without leaking the future
# Note! I did not use k-fold cross validation because this takes random k-folds of the data, but it is time-sensitive and would cause data leakage
# Therefore, I use time series split; same functionality, but takes subsets of data in CHRONOGICAL ORDER to prevent time leakage

# Step 4: We can try a different model, like a gradient-boosted classifier and see if it performs better
# The next step here is to create the new model and evaluate performance; a calibrated historical gradient boosting classifier; then compare the models
"""
Just got the best params and print output in documentation
Got the logreg2_finetuned and pyplot printed out too; can use these in the AI later to compare
Next step is to create the gradient-boosted model, then run similar thing and compare to what we just got
Keep all statistics, plots, models
"""
# Turns out the HGB model with the sigmoid function is better, so we will keep this model for our further analysis for now

# Step 5: Based on the AI, another step we can do now is to run this refined HGB model on another set of data (2024 data next), and then look for drift, errors, and further fixes
# We could also try to scale more in-depth to the individual player level; after, the goal is to emulate botic van de zandschulp's confidence level over time
"""
5) Produce useful outputs
Goal: make the model actionable. In other words, make it more interpretable to humans so that I can know what the results show and what to do with obtained results
Per-player confidence curve: generate CSV/plot for a few players (e.g., Botic, Alcaraz) on 2023.
Per-match predictions CSV (test/OOS) with p1/p2 names, prob, and outcome—easy to inspect.
So our model goes through the realm from code to more interpretable, trustworthy, iterative model
"""
"""
First batch of code for the fifth step, I ran and got the csv file with the predictions for each player winning specific matches; more interpretable
Second batch of code for the fifth step as well, ran and got the confidence numbers for players per match, by player
Third batch of code for the fifth step as well, need to put some arguments in order to retrieve the outputs, which are confidence line plots PER PLAYER; very useful
"""

"""
6) Freeze a v1 and document
Goal: reproducibility + deployment.
Refit the chosen model on all pre-OOS data (e.g., 2021–2022), with your chosen features + calibration. Save as models/match_confidence_v1.pkl.
For reproducibility and deployment, I now need to freeze and finalize a model, so I can export it and just continue utilizing it
For deployment:
refit the chosen model on all available pre-OOS data (e.g., all of 2022; if you later add a 2021+2022 concat, use that) ⇒ more training data → slightly better estimates than the earlier 70/30 split,
bake in the exact preprocessing + features + calibration in one artifact,
save it with the exact feature list so inference is unambiguous.
Make the Model.MD card for interpretability when pushing to Github
Have a simple CLI script that allows for users to get the probability a player wins in a match against another based on their confidence levels; simple usage here
"""

# Step 6.5: I will implement an unforeseen_match.py that predicts the chance a player wins a match against another that HAS NOT happened yet 

"""
Delete this part when done with this step or paraphrase: Yes — this is the next step that enables prediction for unforeseen matchups. 
Your earlier CLI was for known rows (good for sanity checks and explaining historical games). 
This unseen predictor lets you ask, 
“What if these two played tomorrow on clay in a quarter-final?” using the 
latest available history up to a chosen date.
"""

"""
Next Steps Now after the Pushing of the First Version:
7) Ongoing: monitoring & slices
Goal: trust over time.
When you get 2024, repeat OOS evaluation (train ≤2023, test 2024).
Slice metrics by surface, round, and has_full_prevK to make sure calibration holds where data are thin.
"""