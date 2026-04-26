# utils/grid_search.py
import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score
from models.xgboost_like import MyXGBoostLikeClassifier

def manual_grid_search(X, y, param_grid, cv=10, random_state=42):
    """
    Manual grid search with Stratified 10-fold CV.
    """
    skf = StratifiedKFold(n_splits=cv, shuffle=True, random_state=random_state)

    best_acc = -1
    best_params = None

    for n_estimators in param_grid['n_estimators']:
        for max_depth in param_grid['max_depth']:
            for lr in param_grid['learning_rate']:

                acc_list = []

                for train_idx, val_idx in skf.split(X, y):
                    X_tr, X_val = X[train_idx], X[val_idx]
                    y_tr, y_val = y[train_idx], y[val_idx]

                    model = MyXGBoostLikeClassifier(
                        n_estimators=n_estimators,
                        max_depth=max_depth,
                        learning_rate=lr,
                        random_state=random_state
                    )
                    model.fit(X_tr, y_tr)

                    y_pred = model.predict(X_val)
                    acc_list.append(accuracy_score(y_val, y_pred))

                mean_acc = np.mean(acc_list)

                if mean_acc > best_acc:
                    best_acc = mean_acc
                    best_params = {
                        "n_estimators": n_estimators,
                        "max_depth": max_depth,
                        "learning_rate": lr
                    }
                    print(f"New best params {best_params}, CV acc={mean_acc:.4f}")

    return best_params, best_acc
