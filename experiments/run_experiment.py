"""
Main experiment script for breast cancer diagnosis using SVM and feature selection.

This script reproduces the results from the paper:
"Support Vector Machines Combined with Feature Selection for Breast Cancer Diagnosis"
by Mehmet Fatih Akay.
"""

import sys
import json
import time
from pathlib import Path
from typing import Dict, List
import numpy as np

# Add parent directory to path for imports
sys.path.append(str(Path(__file__).parent.parent))

from src.data.data_loader import load_breast_cancer_data, split_data
from src.feature_selection.fscore import (
    rank_features_by_fscore,
    select_features,
    print_fscore_ranking
)
from src.models.svm_classifier import SVMClassifier
from src.evaluation.metrics import calculate_metrics, print_metrics
from src.visualization.plots import (
    plot_fscore,
    plot_accuracy_comparison,
    plot_confusion_matrix,
    plot_metrics_table,
    plot_roc_curve
)
from src.utils.config import Config


class ExperimentRunner:
    """Main experiment runner for the breast cancer diagnosis project."""

    def __init__(self):
        """Initialize experiment runner."""
        self.results = {
            'fscores': {},  # F-scores for each split
            'accuracies': {},  # Accuracies for each split and model
            'model5_metrics': {},  # Detailed metrics for Model #5
            'best_params': {},  # Best SVM parameters for each configuration
        }

        Config.ensure_results_dir()

    def run_all_experiments(self) -> None:
        """Run all experiments for all data splits and models."""
        print("=" * 80)
        print("BREAST CANCER DIAGNOSIS USING SVM AND FEATURE SELECTION")
        print("=" * 80)
        print(f"Reproducing results from Mehmet Fatih Akay's paper")
        print(f"Random seed: {Config.RANDOM_SEED}")
        print(f"Cross-validation folds: {Config.CV_FOLDS}")
        print("=" * 80)

        # Load data
        print("\nLoading dataset...")
        X, y = load_breast_cancer_data()

        # Run experiments for each split ratio
        for train_ratio, test_ratio in Config.SPLIT_RATIOS:
            split_name = Config.get_split_name(train_ratio, test_ratio)
            print(f"\n{'=' * 80}")
            print(f"EXPERIMENT: {split_name} Train-Test Split")
            print(f"{'=' * 80}")

            self.run_experiment_for_split(X, y, train_ratio, test_ratio, split_name)

        # Generate visualizations
        self.generate_visualizations()

        # Save results
        self.save_results()

        print("\n" + "=" * 80)
        print("ALL EXPERIMENTS COMPLETED!")
        print("=" * 80)
        self.print_summary()

    def run_experiment_for_split(
        self,
        X: np.ndarray,
        y: np.ndarray,
        train_ratio: float,
        test_ratio: float,
        split_name: str
    ) -> None:
        """
        Run experiment for a specific train-test split.

        Args:
            X: Full feature matrix
            y: Full label vector
            train_ratio: Training set ratio
            test_ratio: Test set ratio
            split_name: Name of the split (e.g., "80-20")
        """
        # Split data
        X_train, X_test, y_train, y_test = split_data(X, y, train_ratio, test_ratio)

        # Calculate F-scores on training set
        print("\nCalculating F-scores for feature ranking...")
        feature_indices, fscores = rank_features_by_fscore(X_train, y_train)

        # Store F-scores
        self.results['fscores'][split_name] = {
            'indices': feature_indices.tolist(),
            'scores': fscores.tolist()
        }

        # Print feature ranking
        print_fscore_ranking(feature_indices, fscores)

        # Initialize accuracy storage for this split
        self.results['accuracies'][split_name] = {}

        # Run experiments for all 9 models (N=1 to 9 features)
        for n_features in range(1, Config.NUM_FEATURES + 1):
            print(f"\n{'-' * 80}")
            print(f"Model #{n_features}: Using top {n_features} feature(s)")
            print(f"{'-' * 80}")

            # Select features
            X_train_selected = select_features(X_train, feature_indices, n_features)
            X_test_selected = select_features(X_test, feature_indices, n_features)

            selected_feature_names = [
                Config.FEATURE_NAMES[idx] for idx in feature_indices[:n_features]
            ]
            print(f"Selected features: {', '.join(selected_feature_names)}")

            # Train SVM with Grid Search
            start_time = time.time()

            classifier = SVMClassifier()
            classifier.fit(X_train_selected, y_train, verbose=1)

            training_time = time.time() - start_time

            # Make predictions
            y_pred = classifier.predict(X_test_selected)

            # Calculate metrics
            metrics = calculate_metrics(y_test, y_pred)

            # Store results
            self.results['accuracies'][split_name][n_features] = metrics['accuracy']

            # Store detailed metrics for Model #5
            if n_features == 5:
                self.results['model5_metrics'][split_name] = metrics
                self.results['best_params'][f"{split_name}_model5"] = classifier.get_best_params()

            # Print results
            print(f"\nTraining time: {training_time:.2f} seconds")
            print_metrics(metrics, f"Model #{n_features}")

            # Store best parameters
            best_params = classifier.get_best_params()
            self.results['best_params'][f"{split_name}_model{n_features}"] = best_params

    def generate_visualizations(self) -> None:
        """Generate all visualization plots."""
        print("\n" + "=" * 80)
        print("GENERATING VISUALIZATIONS")
        print("=" * 80)

        results_dir = Config.RESULTS_PATH

        # 1. Plot F-scores (using 80-20 split as reference)
        if '80-20' in self.results['fscores']:
            fscore_data = self.results['fscores']['80-20']
            indices = np.array(fscore_data['indices'])
            scores = np.array(fscore_data['scores'])

            print("\n1. Generating F-score plot...")
            plot_fscore(
                indices,
                scores,
                save_path=results_dir / 'fscore_ranking.png'
            )

        # 2. Plot accuracy comparison
        print("\n2. Generating accuracy comparison plot...")
        plot_accuracy_comparison(
            self.results['accuracies'],
            save_path=results_dir / 'accuracy_comparison.png'
        )

        # 3. Plot Model #5 metrics table
        print("\n3. Generating Model #5 metrics table...")
        plot_metrics_table(
            self.results['model5_metrics'],
            save_path=results_dir / 'model5_metrics_table.png'
        )

        # 4. Plot confusion matrices for Model #5
        print("\n4. Generating confusion matrices for Model #5...")
        from src.evaluation.metrics import ConfusionMatrix

        for split_name, metrics in self.results['model5_metrics'].items():
            cm = ConfusionMatrix(
                true_positive=metrics['tp'],
                true_negative=metrics['tn'],
                false_positive=metrics['fp'],
                false_negative=metrics['fn']
            )

            plot_confusion_matrix(
                cm,
                split_name,
                "Model #5",
                save_path=results_dir / f'confusion_matrix_{split_name}.png'
            )

        print("\nAll visualizations saved to:", results_dir)

    def save_results(self) -> None:
        """Save experiment results to JSON file."""
        results_file = Config.RESULTS_PATH / 'experiment_results.json'

        with open(results_file, 'w') as f:
            json.dump(self.results, f, indent=2)

        print(f"\nResults saved to: {results_file}")

    def print_summary(self) -> None:
        """Print summary of key results."""
        print("\n" + "=" * 80)
        print("SUMMARY OF KEY RESULTS")
        print("=" * 80)

        # Print best accuracy for each split
        print("\nBest Accuracies (Model #5):")
        for split_name in ['50-50', '70-30', '80-20']:
            if split_name in self.results['model5_metrics']:
                acc = self.results['model5_metrics'][split_name]['accuracy']
                print(f"  {split_name} split: {acc:.2f}%")

        # Highlight 80-20 result
        if '80-20' in self.results['model5_metrics']:
            print("\n" + "-" * 80)
            print("TARGET RESULT (80-20 split, Model #5):")
            print("-" * 80)
            metrics = self.results['model5_metrics']['80-20']
            print(f"  Classification Accuracy: {metrics['accuracy']:.2f}%")
            print(f"  Sensitivity:            {metrics['sensitivity']:.2f}%")
            print(f"  Specificity:            {metrics['specificity']:.2f}%")
            print(f"  PPV:                    {metrics['ppv']:.2f}%")
            print(f"  NPV:                    {metrics['npv']:.2f}%")
            print("\n  Paper's reported accuracy: 99.51%")
            diff = metrics['accuracy'] - 99.51
            print(f"  Difference: {diff:+.2f}%")

        # Print feature ranking
        if '80-20' in self.results['fscores']:
            print("\n" + "-" * 80)
            print("Feature Ranking (by F-score):")
            print("-" * 80)
            indices = self.results['fscores']['80-20']['indices']
            feature_names = [Config.FEATURE_NAMES[i] for i in indices]
            print("  " + " > ".join([f"F{i+1}" for i in indices]))
            print("\n  (Top 5 features used in Model #5: " +
                  ", ".join([f"F{indices[i]+1}" for i in range(5)]) + ")")


def main():
    """Main entry point."""
    runner = ExperimentRunner()
    runner.run_all_experiments()


if __name__ == "__main__":
    main()
