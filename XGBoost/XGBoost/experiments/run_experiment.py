import os
import json
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from models.fscore import compute_f_scores
from utils.grid_search import manual_grid_search
from models.xgboost_like import MyXGBoostLikeClassifier
from utils.metrics import compute_metrics

# --------------------------
# Path to dataset
# --------------------------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, "data", "breast-cancer-wisconsin.data")

# Feature names
all_features = ["F1", "F2", "F3", "F4", "F5", "F6", "F7", "F8", "F9"]

# Train-test splits
splits = {
    "50-50": 0.50,
    "70-30": 0.30,
    "80-20": 0.20
}

# Manual hyperparameter grid
param_grid = {
    "n_estimators": [50, 100],
    "max_depth": [2, 3],
    "learning_rate": [0.05, 0.1]
}


# --------------------------
# Load dataset
# --------------------------
def load_data():
    df = pd.read_csv(DATA_PATH, header=None)
    df.replace("?", np.nan, inplace=True)
    df.dropna(inplace=True)
    df = df.astype(float)

    df.columns = ["id"] + all_features + ["label"]
    df["label"] = df["label"].map({2: 0, 4: 1})
    X = df[all_features].values
    y = df["label"].values
    return X, y


# --------------------------
# Main experiment
# --------------------------
if __name__ == "__main__":
    X, y = load_data()

    results = {
        "fscores": {},
        "accuracies": {},
        "model5_metrics": {}
    }

    for split_name, test_size in splits.items():
        print(f"\n========== Running split: {split_name} ==========")

        # Train/test split
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, stratify=y, random_state=42
        )

        # Compute F-score ranking
        f_scores = compute_f_scores(X_train, y_train)
        idx_sorted = np.argsort(-f_scores)
        sorted_features = [all_features[i] for i in idx_sorted]

        # Save F-score info
        results["fscores"][split_name] = {
            "indices": idx_sorted.tolist(),
            "scores": f_scores[idx_sorted].tolist()
        }

        accuracy_dict = {}

        # Loop over models 1–9
        for k in range(1, 10):
            print(f"\n-- Model #{k} ({k} features) --")

            selected = sorted_features[:k]
            feat_idx = [all_features.index(f) for f in selected]

            X_tr_k = X_train[:, feat_idx]
            X_te_k = X_test[:, feat_idx]

            # Manual grid search
            best_params, cv_acc = manual_grid_search(X_tr_k, y_train, param_grid)

            # Train final model
            model = MyXGBoostLikeClassifier(**best_params)
            model.fit(X_tr_k, y_train)

            # Evaluate on test
            y_pred = model.predict(X_te_k)
            y_prob = model.predict_proba(X_te_k)[:, 1]

            metrics = compute_metrics(y_test, y_pred, y_prob)

            # Save accuracy
            accuracy_dict[str(k)] = metrics["acc"] * 100

            # Save model #5 metrics separately
            if k == 5:
                results["model5_metrics"][split_name] = {
                    "accuracy": metrics["acc"] * 100,
                    "sensitivity": metrics["sensitivity"] * 100,
                    "specificity": metrics["specificity"] * 100,
                    "ppv": metrics["PPV"] * 100,
                    "npv": metrics["NPV"] * 100,
                    "tp": int(metrics["cm"][1, 1]),
                    "tn": int(metrics["cm"][0, 0]),
                    "fp": int(metrics["cm"][0, 1]),
                    "fn": int(metrics["cm"][1, 0])
                }

        results["accuracies"][split_name] = accuracy_dict

    # --------------------------
    # Save results to JSON
    # --------------------------
    output_path = os.path.join(BASE_DIR, "experiment_results.json")

    with open(output_path, "w") as f:
        json.dump(results, f, indent=4)

    print(f"\n✨ experiment_results.json saved to: {output_path}")
