"""
F-score based feature selection for discriminating between two classes.
"""

import numpy as np
from typing import List, Tuple

from ..utils.config import Config


def calculate_fscore(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """
    Calculate F-score for each feature to measure discriminative power.

    The F-score for feature i is defined as:

    F_i = (numerator) / (denominator)

    where:
    numerator = (mean_i^(+) - mean_i)^2 + (mean_i^(-) - mean_i)^2
    denominator = (1/(n_+ - 1)) * sum((x_k,i^(+) - mean_i^(+))^2)
                + (1/(n_- - 1)) * sum((x_k,i^(-) - mean_i^(-))^2)

    where:
    - mean_i: overall mean of feature i
    - mean_i^(+): mean of feature i in positive class (malignant, y=1)
    - mean_i^(-): mean of feature i in negative class (benign, y=0)
    - n_+: number of positive samples
    - n_-: number of negative samples

    Args:
        X: Feature matrix of shape (n_samples, n_features)
        y: Binary labels of shape (n_samples,) where 0=benign, 1=malignant

    Returns:
        F-scores for each feature, shape (n_features,)
    """
    n_samples, n_features = X.shape

    # Separate data by class
    X_positive = X[y == 1]  # Malignant
    X_negative = X[y == 0]  # Benign

    n_positive = len(X_positive)
    n_negative = len(X_negative)

    # Calculate means
    mean_overall = np.mean(X, axis=0)  # Shape: (n_features,)
    mean_positive = np.mean(X_positive, axis=0)  # Shape: (n_features,)
    mean_negative = np.mean(X_negative, axis=0)  # Shape: (n_features,)

    # Calculate numerator: (mean^(+) - mean)^2 + (mean^(-) - mean)^2
    numerator = (
        (mean_positive - mean_overall) ** 2 +
        (mean_negative - mean_overall) ** 2
    )

    # Calculate denominator: within-class variance
    # Positive class variance
    variance_positive = np.sum((X_positive - mean_positive) ** 2, axis=0) / (n_positive - 1)

    # Negative class variance
    variance_negative = np.sum((X_negative - mean_negative) ** 2, axis=0) / (n_negative - 1)

    denominator = variance_positive + variance_negative

    # Calculate F-score (avoid division by zero)
    fscores = np.divide(
        numerator,
        denominator,
        out=np.zeros_like(numerator),
        where=denominator != 0
    )

    return fscores


def rank_features_by_fscore(X: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Rank features by their F-scores in descending order.

    Args:
        X: Feature matrix of shape (n_samples, n_features)
        y: Binary labels of shape (n_samples,)

    Returns:
        Tuple of:
            - Feature indices sorted by F-score (descending)
            - Corresponding F-scores (descending)
    """
    fscores = calculate_fscore(X, y)

    # Get indices that would sort F-scores in descending order
    sorted_indices = np.argsort(fscores)[::-1]

    return sorted_indices, fscores[sorted_indices]


def select_features(
    X: np.ndarray,
    feature_indices: np.ndarray,
    n_features: int
) -> np.ndarray:
    """
    Select top N features based on provided feature indices.

    Args:
        X: Feature matrix of shape (n_samples, n_all_features)
        feature_indices: Indices of features sorted by importance
        n_features: Number of top features to select

    Returns:
        Feature matrix with selected features, shape (n_samples, n_features)

    Raises:
        ValueError: If n_features is invalid
    """
    if n_features < 1 or n_features > X.shape[1]:
        raise ValueError(
            f"n_features must be between 1 and {X.shape[1]}, got {n_features}"
        )

    selected_indices = feature_indices[:n_features]
    return X[:, selected_indices]


def print_fscore_ranking(
    feature_indices: np.ndarray,
    fscores: np.ndarray,
    feature_names: List[str] = None
) -> None:
    """
    Print feature ranking based on F-scores.

    Args:
        feature_indices: Feature indices sorted by F-score (descending)
        fscores: Corresponding F-scores
        feature_names: Optional list of feature names
    """
    if feature_names is None:
        feature_names = Config.FEATURE_NAMES

    print("\nFeature Ranking by F-score:")
    print("=" * 70)
    print(f"{'Rank':<6} {'Feature Index':<15} {'Feature Name':<35} {'F-score':<10}")
    print("-" * 70)

    for rank, (idx, score) in enumerate(zip(feature_indices, fscores), 1):
        feature_name = feature_names[idx] if idx < len(feature_names) else f"F{idx+1}"
        print(f"{rank:<6} {idx+1:<15} {feature_name:<35} {score:<10.4f}")

    print("=" * 70)


if __name__ == "__main__":
    # Test F-score calculation
    from ..data.data_loader import load_breast_cancer_data, split_data

    print("Testing F-score feature selection...")

    # Load data
    X, y = load_breast_cancer_data()

    # Test on 80-20 split
    X_train, X_test, y_train, y_test = split_data(X, y, 0.8, 0.2)

    # Calculate and rank features
    feature_indices, fscores = rank_features_by_fscore(X_train, y_train)

    # Print ranking
    print_fscore_ranking(feature_indices, fscores)

    # Test feature selection for Model #5 (top 5 features)
    X_train_selected = select_features(X_train, feature_indices, 5)
    print(f"\nModel #5 features shape: {X_train_selected.shape}")
    print(f"Selected feature indices: {feature_indices[:5] + 1}")  # +1 for 1-based indexing
