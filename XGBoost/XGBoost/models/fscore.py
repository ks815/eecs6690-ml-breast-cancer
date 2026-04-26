# models/fscore.py
import numpy as np

def compute_f_scores(X, y):
    """
    Compute F-scores for each feature (training set only).
    """
    n_samples, n_features = X.shape
    f_scores = np.zeros(n_features)

    pos = (y == 1)
    neg = (y == 0)

    for i in range(n_features):
        x = X[:, i]
        mean_all = x.mean()

        x_pos = x[pos]
        x_neg = x[neg]

        mean_pos = x_pos.mean()
        mean_neg = x_neg.mean()

        var_pos = ((x_pos - mean_pos)**2).sum() / max(len(x_pos) - 1, 1)
        var_neg = ((x_neg - mean_neg)**2).sum() / max(len(x_neg) - 1, 1)

        numerator = (mean_pos - mean_all)**2 + (mean_neg - mean_all)**2
        denominator = var_pos + var_neg

        f_scores[i] = numerator / denominator if denominator > 0 else 0

    return f_scores
