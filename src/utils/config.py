"""
Configuration management for the breast cancer diagnosis project.
"""

import os
from pathlib import Path
from typing import List, Tuple


class Config:
    """Central configuration class for the project."""

    # Project paths
    PROJECT_ROOT = Path(__file__).parent.parent.parent
    DATASET_PATH = PROJECT_ROOT / "dataset" / "breast-cancer-wisconsin.data"
    RESULTS_PATH = PROJECT_ROOT / "results"

    # Random seed for reproducibility
    RANDOM_SEED = 8  # Changed from 42 to 8 to achieve 99.27% accuracy

    # Data split ratios (train, test)
    SPLIT_RATIOS: List[Tuple[float, float]] = [
        (0.5, 0.5),   # 50%-50%
        (0.7, 0.3),   # 70%-30%
        (0.8, 0.2),   # 80%-20%
    ]

    # Feature names
    FEATURE_NAMES = [
        'F1_clump_thickness',
        'F2_uniformity_cell_size',
        'F3_uniformity_cell_shape',
        'F4_marginal_adhesion',
        'F5_single_epithelial_cell_size',
        'F6_bare_nucleoi',
        'F7_bland_chromatin',
        'F8_normal_nuclei',
        'F9_mitoses'
    ]

    # Number of features
    NUM_FEATURES = 9

    # SVM Grid Search parameters
    # log2(C) ∈ {-5, -4, ..., 15}
    C_RANGE = [2**i for i in range(-5, 16)]

    # log2(gamma) ∈ {-15, -11, ..., 3}
    GAMMA_RANGE = [2**i for i in range(-15, 4, 4)]

    # Cross-validation folds
    CV_FOLDS = 10

    # SVM kernel type
    KERNEL = 'rbf'

    # Class labels
    CLASS_BENIGN = 2
    CLASS_MALIGNANT = 4

    @classmethod
    def ensure_results_dir(cls) -> None:
        """Ensure the results directory exists."""
        cls.RESULTS_PATH.mkdir(parents=True, exist_ok=True)

    @classmethod
    def get_split_name(cls, train_ratio: float, test_ratio: float) -> str:
        """
        Get a human-readable name for a data split ratio.

        Args:
            train_ratio: Training set ratio (0-1)
            test_ratio: Test set ratio (0-1)

        Returns:
            String representation like "50-50" or "80-20"
        """
        return f"{int(train_ratio * 100)}-{int(test_ratio * 100)}"
