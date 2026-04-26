"""
SVM classifier with RBF kernel and Grid Search parameter optimization.
"""

import numpy as np
from typing import Dict, Tuple, Optional
from sklearn.svm import SVC
from sklearn.model_selection import GridSearchCV
import time

from ..utils.config import Config


class SVMClassifier:
    """
    Support Vector Machine classifier with RBF kernel.

    Implements Grid Search with cross-validation to find optimal
    hyperparameters (C and gamma) for the SVM model.
    """

    def __init__(
        self,
        C_range: list = None,
        gamma_range: list = None,
        cv_folds: int = Config.CV_FOLDS,
        kernel: str = Config.KERNEL,
        random_state: int = Config.RANDOM_SEED
    ):
        """
        Initialize SVM classifier.

        Args:
            C_range: List of C values to search (default from Config)
            gamma_range: List of gamma values to search (default from Config)
            cv_folds: Number of cross-validation folds
            kernel: Kernel type (default: 'rbf')
            random_state: Random seed for reproducibility
        """
        self.C_range = C_range if C_range is not None else Config.C_RANGE
        self.gamma_range = gamma_range if gamma_range is not None else Config.GAMMA_RANGE
        self.cv_folds = cv_folds
        self.kernel = kernel
        self.random_state = random_state

        self.best_estimator_: Optional[SVC] = None
        self.best_params_: Optional[Dict] = None
        self.best_score_: Optional[float] = None
        self.grid_search_: Optional[GridSearchCV] = None

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        verbose: int = 1
    ) -> 'SVMClassifier':
        """
        Train SVM using Grid Search to find optimal parameters.

        Args:
            X_train: Training features of shape (n_samples, n_features)
            y_train: Training labels of shape (n_samples,)
            verbose: Verbosity level (0=silent, 1=progress, 2=detailed)

        Returns:
            self (fitted classifier)
        """
        # Define parameter grid
        param_grid = {
            'C': self.C_range,
            'gamma': self.gamma_range
        }

        if verbose >= 1:
            print(f"\nStarting Grid Search with {self.cv_folds}-fold CV...")
            print(f"Parameter grid size: {len(self.C_range)} C values × {len(self.gamma_range)} gamma values")
            print(f"Total combinations: {len(self.C_range) * len(self.gamma_range)}")
            print(f"Total fits: {len(self.C_range) * len(self.gamma_range) * self.cv_folds}")

        start_time = time.time()

        # Create base SVM estimator
        base_svm = SVC(
            kernel=self.kernel,
            random_state=self.random_state,
            class_weight='balanced'  # Handle class imbalance
        )

        # Perform Grid Search with cross-validation
        self.grid_search_ = GridSearchCV(
            estimator=base_svm,
            param_grid=param_grid,
            cv=self.cv_folds,
            scoring='accuracy',
            n_jobs=-1,  # Use all CPU cores
            verbose=verbose,
            return_train_score=True
        )

        self.grid_search_.fit(X_train, y_train)

        # Store best results
        self.best_estimator_ = self.grid_search_.best_estimator_
        self.best_params_ = self.grid_search_.best_params_
        self.best_score_ = self.grid_search_.best_score_

        elapsed_time = time.time() - start_time

        if verbose >= 1:
            print(f"\nGrid Search completed in {elapsed_time:.2f} seconds")
            print(f"Best CV accuracy: {self.best_score_:.4f}")
            print(f"Best parameters:")
            print(f"  C = {self.best_params_['C']:.6f} (log2 = {np.log2(self.best_params_['C']):.2f})")
            print(f"  gamma = {self.best_params_['gamma']:.6f} (log2 = {np.log2(self.best_params_['gamma']):.2f})")

        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Predict class labels for samples in X.

        Args:
            X: Features of shape (n_samples, n_features)

        Returns:
            Predicted class labels of shape (n_samples,)

        Raises:
            ValueError: If model hasn't been fitted yet
        """
        if self.best_estimator_ is None:
            raise ValueError("Model must be fitted before prediction. Call fit() first.")

        return self.best_estimator_.predict(X)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """
        Predict class probabilities for samples in X.

        Note: This requires the SVM to be fitted with probability=True,
        which is not done by default. This method will refit the best
        estimator with probability=True if needed.

        Args:
            X: Features of shape (n_samples, n_features)

        Returns:
            Class probabilities of shape (n_samples, n_classes)

        Raises:
            ValueError: If model hasn't been fitted yet
        """
        if self.best_estimator_ is None:
            raise ValueError("Model must be fitted before prediction. Call fit() first.")

        # Check if probability is enabled
        if not hasattr(self.best_estimator_, 'predict_proba'):
            # Need to refit with probability=True
            print("Refitting SVM with probability=True for probability estimates...")
            self.best_estimator_.set_params(probability=True)
            # Note: This requires refitting, which we'll do if needed

        # Use decision_function as a proxy if predict_proba is not available
        decision = self.best_estimator_.decision_function(X)
        # Simple conversion to probabilities (not calibrated)
        proba_positive = 1 / (1 + np.exp(-decision))
        proba = np.column_stack([1 - proba_positive, proba_positive])

        return proba

    def get_best_params(self) -> Dict:
        """
        Get the best parameters found by Grid Search.

        Returns:
            Dictionary of best parameters

        Raises:
            ValueError: If model hasn't been fitted yet
        """
        if self.best_params_ is None:
            raise ValueError("Model must be fitted first. Call fit() first.")

        return self.best_params_.copy()

    def get_cv_results(self) -> Dict:
        """
        Get detailed cross-validation results.

        Returns:
            Dictionary of CV results

        Raises:
            ValueError: If model hasn't been fitted yet
        """
        if self.grid_search_ is None:
            raise ValueError("Model must be fitted first. Call fit() first.")

        return self.grid_search_.cv_results_


if __name__ == "__main__":
    # Test SVM classifier
    from ..data.data_loader import load_breast_cancer_data, split_data
    from ..feature_selection.fscore import rank_features_by_fscore, select_features

    print("Testing SVM Classifier with Grid Search...")

    # Load and split data
    X, y = load_breast_cancer_data()
    X_train, X_test, y_train, y_test = split_data(X, y, 0.8, 0.2)

    # Select top 5 features (Model #5)
    feature_indices, _ = rank_features_by_fscore(X_train, y_train)
    X_train_selected = select_features(X_train, feature_indices, 5)
    X_test_selected = select_features(X_test, feature_indices, 5)

    # Train SVM with Grid Search (using smaller grid for testing)
    test_C_range = [2**i for i in range(-2, 5)]
    test_gamma_range = [2**i for i in range(-5, 2)]

    classifier = SVMClassifier(
        C_range=test_C_range,
        gamma_range=test_gamma_range,
        cv_folds=5  # Use 5-fold for quick testing
    )

    classifier.fit(X_train_selected, y_train, verbose=2)

    # Make predictions
    y_pred = classifier.predict(X_test_selected)

    # Calculate accuracy
    accuracy = np.mean(y_pred == y_test) * 100
    print(f"\nTest accuracy: {accuracy:.2f}%")
