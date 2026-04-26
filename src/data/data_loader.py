"""
Data loading and preprocessing for breast cancer dataset.
"""

import numpy as np
import pandas as pd
from pathlib import Path
from typing import Tuple
from sklearn.model_selection import train_test_split

from ..utils.config import Config


def load_breast_cancer_data(file_path: Path = Config.DATASET_PATH) -> Tuple[np.ndarray, np.ndarray]:
    """
    Load and preprocess the breast cancer Wisconsin dataset.

    The dataset format:
    - Column 0: Sample ID (ignored)
    - Columns 1-9: Nine features (F1-F9)
    - Column 10: Class label (2=benign, 4=malignant)

    Missing values are represented as '?' and samples containing them are removed.

    Args:
        file_path: Path to the dataset file

    Returns:
        Tuple of (X, y) where:
            X: Feature matrix of shape (n_samples, 9)
            y: Label vector of shape (n_samples,)

    Raises:
        FileNotFoundError: If the dataset file doesn't exist
        ValueError: If the loaded data doesn't meet expected criteria
    """
    if not file_path.exists():
        raise FileNotFoundError(f"Dataset not found at {file_path}")

    # Read the data file
    # The file has no header, and uses comma as delimiter
    column_names = ['id'] + Config.FEATURE_NAMES + ['class']

    df = pd.read_csv(
        file_path,
        header=None,
        names=column_names,
        na_values='?'
    )

    # Remove rows with missing values
    df_clean = df.dropna()

    # Verify the expected number of samples (683 according to the paper)
    n_samples = len(df_clean)
    print(f"Loaded {n_samples} samples after removing missing values")
    print(f"Original samples: {len(df)}, Removed: {len(df) - n_samples}")

    # Extract features (columns 1-9) and labels (column 10)
    X = df_clean[Config.FEATURE_NAMES].values.astype(np.float64)
    y = df_clean['class'].values.astype(np.int32)

    # Verify class distribution
    benign_count = np.sum(y == Config.CLASS_BENIGN)
    malignant_count = np.sum(y == Config.CLASS_MALIGNANT)
    print(f"Class distribution: Benign={benign_count}, Malignant={malignant_count}")

    # Convert labels to binary: 0 for benign, 1 for malignant
    y_binary = (y == Config.CLASS_MALIGNANT).astype(np.int32)

    return X, y_binary


def split_data(
    X: np.ndarray,
    y: np.ndarray,
    train_ratio: float,
    test_ratio: float,
    random_seed: int = Config.RANDOM_SEED
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Split data into training and test sets with specified ratios.

    Args:
        X: Feature matrix of shape (n_samples, n_features)
        y: Label vector of shape (n_samples,)
        train_ratio: Ratio of training samples (0-1)
        test_ratio: Ratio of test samples (0-1)
        random_seed: Random seed for reproducibility

    Returns:
        Tuple of (X_train, X_test, y_train, y_test)

    Raises:
        ValueError: If train_ratio + test_ratio != 1.0
    """
    if not np.isclose(train_ratio + test_ratio, 1.0):
        raise ValueError(
            f"train_ratio ({train_ratio}) + test_ratio ({test_ratio}) must equal 1.0"
        )

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_ratio,
        random_state=random_seed,
        stratify=y  # Maintain class distribution in splits
    )

    print(f"\nData split ({int(train_ratio*100)}-{int(test_ratio*100)}):")
    print(f"  Training samples: {len(X_train)}")
    print(f"  Test samples: {len(X_test)}")
    print(f"  Training distribution: Benign={np.sum(y_train==0)}, Malignant={np.sum(y_train==1)}")
    print(f"  Test distribution: Benign={np.sum(y_test==0)}, Malignant={np.sum(y_test==1)}")

    return X_train, X_test, y_train, y_test


if __name__ == "__main__":
    # Test data loading
    print("Testing data loader...")
    X, y = load_breast_cancer_data()
    print(f"\nDataset shape: X={X.shape}, y={y.shape}")
    print(f"Feature range: [{X.min()}, {X.max()}]")

    # Test data splitting for all ratios
    for train_ratio, test_ratio in Config.SPLIT_RATIOS:
        X_train, X_test, y_train, y_test = split_data(X, y, train_ratio, test_ratio)
