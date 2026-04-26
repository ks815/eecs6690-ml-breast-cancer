"""
Visualization utilities for experiment results.
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from typing import Dict, List, Optional
import pandas as pd

from ..utils.config import Config
from ..evaluation.metrics import ConfusionMatrix


# Set style for better-looking plots
sns.set_style("whitegrid")
sns.set_context("paper", font_scale=1.2)


def plot_fscore(
    feature_indices: np.ndarray,
    fscores: np.ndarray,
    save_path: Optional[Path] = None,
    feature_names: List[str] = None
) -> None:
    """
    Plot F-score values for all features.

    Args:
        feature_indices: Feature indices sorted by F-score (descending)
        fscores: Corresponding F-scores
        save_path: Path to save the figure (optional)
        feature_names: List of feature names
    """
    if feature_names is None:
        feature_names = Config.FEATURE_NAMES

    # Create feature labels (e.g., "F6", "F3", etc.)
    labels = [f"F{idx+1}" for idx in feature_indices]

    fig, ax = plt.subplots(figsize=(10, 6))

    # Create bar plot
    bars = ax.bar(range(len(fscores)), fscores, color='steelblue', alpha=0.8)

    # Highlight top 5 features (Model #5)
    for i in range(min(5, len(bars))):
        bars[i].set_color('darkred')
        bars[i].set_alpha(0.8)

    ax.set_xlabel('Features (ranked by F-score)', fontsize=12, fontweight='bold')
    ax.set_ylabel('F-score Value', fontsize=12, fontweight='bold')
    ax.set_title('Feature Importance using F-score\n(Top 5 highlighted for Model #5)',
                 fontsize=14, fontweight='bold')
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=0)
    ax.grid(axis='y', alpha=0.3)

    # Add value labels on bars
    for i, (bar, score) in enumerate(zip(bars, fscores)):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{score:.2f}',
                ha='center', va='bottom', fontsize=9)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"F-score plot saved to: {save_path}")

    plt.show()
    plt.close()


def plot_accuracy_comparison(
    results: Dict[str, Dict[int, float]],
    save_path: Optional[Path] = None
) -> None:
    """
    Plot classification accuracy comparison for all models and split ratios.

    Args:
        results: Dictionary with structure:
                 {split_name: {n_features: accuracy}}
                 Example: {"80-20": {1: 95.2, 2: 96.5, ...}, ...}
        save_path: Path to save the figure (optional)
    """
    fig, ax = plt.subplots(figsize=(12, 7))

    # Define colors for different splits
    colors = {'50-50': 'blue', '70-30': 'green', '80-20': 'red'}
    markers = {'50-50': 'o', '70-30': 's', '80-20': '^'}

    # Plot lines for each split ratio
    for split_name, accuracies in results.items():
        n_features_list = sorted(accuracies.keys())
        accuracy_list = [accuracies[n] for n in n_features_list]

        ax.plot(n_features_list, accuracy_list,
                marker=markers.get(split_name, 'o'),
                label=f'{split_name} split',
                color=colors.get(split_name, 'black'),
                linewidth=2, markersize=8, alpha=0.7)

    ax.set_xlabel('Number of Features (Model #N)', fontsize=12, fontweight='bold')
    ax.set_ylabel('Classification Accuracy (%)', fontsize=12, fontweight='bold')
    ax.set_title('Classification Accuracy vs. Number of Features\nfor Different Train-Test Splits',
                 fontsize=14, fontweight='bold')
    ax.set_xticks(range(1, 10))
    ax.set_xticklabels([f'#{i}' for i in range(1, 10)])
    ax.legend(loc='best', fontsize=11)
    ax.grid(True, alpha=0.3)
    ax.set_ylim([90, 100.5])  # Focus on the high accuracy range

    # Add horizontal line at 99.51% (paper's best result)
    ax.axhline(y=99.51, color='gray', linestyle='--', linewidth=1, alpha=0.5)
    ax.text(9.2, 99.51, '99.51%\n(paper)', va='center', fontsize=9, color='gray')

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Accuracy comparison plot saved to: {save_path}")

    plt.show()
    plt.close()


def plot_confusion_matrix(
    cm: ConfusionMatrix,
    split_name: str,
    model_name: str,
    save_path: Optional[Path] = None
) -> None:
    """
    Plot confusion matrix as a heatmap.

    Args:
        cm: Confusion matrix
        split_name: Name of the data split (e.g., "80-20")
        model_name: Name of the model (e.g., "Model #5")
        save_path: Path to save the figure (optional)
    """
    # Create matrix for visualization
    matrix = np.array([
        [cm.true_negative, cm.false_positive],
        [cm.false_negative, cm.true_positive]
    ])

    fig, ax = plt.subplots(figsize=(8, 6))

    # Create heatmap
    sns.heatmap(matrix, annot=True, fmt='d', cmap='Blues',
                cbar_kws={'label': 'Count'},
                ax=ax, annot_kws={'fontsize': 16, 'fontweight': 'bold'})

    ax.set_xlabel('Predicted Label', fontsize=12, fontweight='bold')
    ax.set_ylabel('Actual Label', fontsize=12, fontweight='bold')
    ax.set_title(f'Confusion Matrix: {model_name} ({split_name} split)',
                 fontsize=14, fontweight='bold')
    ax.set_xticklabels(['Benign (0)', 'Malignant (1)'], fontsize=11)
    ax.set_yticklabels(['Benign (0)', 'Malignant (1)'], fontsize=11, rotation=0)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Confusion matrix plot saved to: {save_path}")

    plt.show()
    plt.close()


def plot_roc_curve(
    fpr: np.ndarray,
    tpr: np.ndarray,
    auc_score: float,
    split_name: str,
    model_name: str,
    save_path: Optional[Path] = None
) -> None:
    """
    Plot ROC curve.

    Args:
        fpr: False positive rates
        tpr: True positive rates
        auc_score: Area under the curve
        split_name: Name of the data split
        model_name: Name of the model
        save_path: Path to save the figure (optional)
    """
    fig, ax = plt.subplots(figsize=(8, 8))

    # Plot ROC curve
    ax.plot(fpr, tpr, color='darkorange', lw=2,
            label=f'ROC curve (AUC = {auc_score:.4f})')

    # Plot diagonal line (random classifier)
    ax.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--',
            label='Random classifier')

    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel('False Positive Rate', fontsize=12, fontweight='bold')
    ax.set_ylabel('True Positive Rate', fontsize=12, fontweight='bold')
    ax.set_title(f'ROC Curve: {model_name} ({split_name} split)',
                 fontsize=14, fontweight='bold')
    ax.legend(loc='lower right', fontsize=11)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"ROC curve plot saved to: {save_path}")

    plt.show()
    plt.close()


def plot_metrics_table(
    results: Dict[str, Dict[str, float]],
    save_path: Optional[Path] = None
) -> None:
    """
    Create a table visualization of Model #5 metrics for all splits.

    Args:
        results: Dictionary with structure:
                 {split_name: {metric_name: value}}
        save_path: Path to save the figure (optional)
    """
    # Convert to DataFrame for easy plotting
    df = pd.DataFrame(results).T
    df = df[['accuracy', 'sensitivity', 'specificity', 'ppv', 'npv']]

    # Rename columns for display
    df.columns = ['Accuracy', 'Sensitivity', 'Specificity', 'PPV', 'NPV']

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.axis('tight')
    ax.axis('off')

    # Create table
    table_data = []
    for split_name, row in df.iterrows():
        table_data.append([split_name] + [f"{v:.2f}%" for v in row.values])

    table = ax.table(cellText=table_data,
                     colLabels=['Split'] + list(df.columns),
                     cellLoc='center',
                     loc='center',
                     bbox=[0, 0, 1, 1])

    table.auto_set_font_size(False)
    table.set_fontsize(11)
    table.scale(1, 2)

    # Style header
    for i in range(len(df.columns) + 1):
        table[(0, i)].set_facecolor('#4CAF50')
        table[(0, i)].set_text_props(weight='bold', color='white')

    # Style rows
    for i in range(1, len(table_data) + 1):
        table[(i, 0)].set_facecolor('#f0f0f0')
        table[(i, 0)].set_text_props(weight='bold')

    plt.title('Model #5 Performance Metrics Across Different Splits',
              fontsize=14, fontweight='bold', pad=20)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Metrics table saved to: {save_path}")

    plt.show()
    plt.close()


if __name__ == "__main__":
    # Test visualizations with dummy data
    print("Testing visualization functions...")

    # Test F-score plot
    test_indices = np.array([5, 2, 1, 0, 6, 7, 4, 3, 8])  # F6, F3, F2, F1, ...
    test_scores = np.array([0.85, 0.72, 0.68, 0.65, 0.52, 0.48, 0.35, 0.28, 0.15])
    plot_fscore(test_indices, test_scores)

    # Test accuracy comparison
    test_results = {
        '50-50': {i: 93 + i * 0.5 for i in range(1, 10)},
        '70-30': {i: 94 + i * 0.6 for i in range(1, 10)},
        '80-20': {i: 95 + i * 0.5 for i in range(1, 10)}
    }
    plot_accuracy_comparison(test_results)

    # Test confusion matrix
    from ..evaluation.metrics import ConfusionMatrix
    test_cm = ConfusionMatrix(
        true_positive=82,
        true_negative=54,
        false_positive=1,
        false_negative=0
    )
    plot_confusion_matrix(test_cm, "80-20", "Model #5")
