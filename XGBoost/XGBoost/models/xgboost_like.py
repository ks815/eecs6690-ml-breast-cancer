# models/xgboost_like.py
import numpy as np
from sklearn.tree import DecisionTreeRegressor

class MyXGBoostLikeClassifier:
    """
    Simplified XGBoost-like classifier implemented from scratch.
    Contains logistic loss, first-order boosting, subsample, colsample.
    """

    def __init__(self,
                 n_estimators=100,
                 max_depth=3,
                 learning_rate=0.1,
                 subsample=1.0,
                 colsample_bytree=1.0,
                 random_state=None):

        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.subsample = subsample
        self.colsample_bytree = colsample_bytree
        self.random_state = random_state

        self.trees_ = []
        self.features_per_tree_ = []
        self.base_score_ = 0.0

    def _sigmoid(self, x):
        return 1.0 / (1 + np.exp(-x))

    def fit(self, X, y):
        X = np.asarray(X)
        y = np.asarray(y).astype(float)
        n_samples, n_features = X.shape

        rng = np.random.RandomState(self.random_state)
        self.trees_ = []
        self.features_per_tree_ = []

        # Initialize with prior logit
        p = np.clip(y.mean(), 1e-6, 1 - 1e-6)
        self.base_score_ = np.log(p / (1 - p))
        f = np.full(n_samples, self.base_score_)

        for m in range(self.n_estimators):

            # Row sampling
            if self.subsample < 1.0:
                row_idx = rng.choice(n_samples,
                                     size=int(n_samples * self.subsample),
                                     replace=False)
            else:
                row_idx = np.arange(n_samples)

            # Feature sampling
            if self.colsample_bytree < 1.0:
                feat_idx = rng.choice(n_features,
                                      size=int(n_features * self.colsample_bytree),
                                      replace=False)
            else:
                feat_idx = np.arange(n_features)

            X_sub = X[row_idx][:, feat_idx]

            # Residual = y - p
            p_hat = self._sigmoid(f[row_idx])
            residual = y[row_idx] - p_hat

            tree = DecisionTreeRegressor(max_depth=self.max_depth)
            tree.fit(X_sub, residual)

            # Update global f(x)
            update = tree.predict(X[:, feat_idx])
            f += self.learning_rate * update

            self.trees_.append(tree)
            self.features_per_tree_.append(feat_idx)

    def _decision_function(self, X):
        X = np.asarray(X)
        n_samples = X.shape[0]
        f = np.full(n_samples, self.base_score_)
        for tree, feat_idx in zip(self.trees_, self.features_per_tree_):
            f += self.learning_rate * tree.predict(X[:, feat_idx])
        return f

    def predict_proba(self, X):
        f = self._decision_function(X)
        p_pos = self._sigmoid(f)
        return np.vstack([1 - p_pos, p_pos]).T

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)
