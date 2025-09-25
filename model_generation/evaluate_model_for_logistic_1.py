from pathlib import Path # Evaluate the trained model on UNFORESEEN, TEST DATA
import joblib, pandas as pd
from sklearn.metrics import roc_auc_score, log_loss, brier_score_loss, accuracy_score
from sklearn.calibration import calibration_curve
import matplotlib.pyplot as plt

def load(csv):
    df = pd.read_csv(csv, parse_dates=["tourney_date"]).sort_values("tourney_date")
    return df

if __name__ == "__main__":
    model_path = Path("models/match_logreg1.pkl") # Make sure to change this path if you change the model name or the model type you use
    oos_csv    = Path("match_level_2023_warmstart.csv") # Same here; have to be constantly updating the files and data you use

    bundle = joblib.load(model_path) # Write the model to disk
    model, feats = bundle["model"], bundle["features"]

    df = load(oos_csv)
    X, y = df[feats].astype(float).values, df["y_p1_won"].astype(int).values # Builds the inputs X and labels y; y is the target, 1 if p1 won, 0 else
    p    = model.predict_proba(X)[:,1] # Get the predicted probability that the positive class occurs; so therefore the probability that p1 wins

    print("== 2023 out-of-sample ==") # The evaluation metrics here after making predictions with model
    print("AUC    :", roc_auc_score(y, p))
    print("LogLoss:", log_loss(y, p))
    print("Brier  :", brier_score_loss(y, p))
    print("Acc@.5:", accuracy_score(y, (p>=0.5).astype(int)))

    # calibration plot
    # The reliability/calibration plot 
    prob_true, prob_pred = calibration_curve(y, p, n_bins=10, strategy="quantile")
    Path("plots").mkdir(exist_ok=True)
    plt.figure(); plt.plot([0,1],[0,1],'--'); plt.plot(prob_pred, prob_true, marker='o')
    plt.xlabel("Predicted prob (p1 wins)"); plt.ylabel("Observed frequency")
    plt.title("Reliability (2023 OOS)"); plt.tight_layout()
    plt.savefig("plots/calibration_curve_2023.png", dpi=160)
    print("Saved plots/calibration_curve_2023.png")