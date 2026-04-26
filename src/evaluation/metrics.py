"""
Performance evaluation metrics for binary classification.
"""

import numpy as np
from dataclasses import dataclass
from typing import Dict, Tuple
from sklearn.metrics import roc_curve, auc, confusion_matrix as sk_confusion_matrix


@dataclass
class ConfusionMatrix:
    """
    Confusion matrix for binary classification.

    For breast cancer diagnosis:
    - Positive class (1): Malignant
    - Negative class (0): Benign
    """
    true_positive: int   # TP: Correctly identified malignant cases
    true_negative: int   # TN: Correctly identified benign cases
    false_positive: int  # FP: Benign cases incorrectly identified as malignant
    false_negative: int  # FN: Malignant cases incorrectly identified as benign

    @classmethod
    def from_predictions(cls, y_true: np.ndarray, y_pred: np.ndarray) -> 'ConfusionMatrix':
        """
        Create confusion matrix from true and predicted labels.

        Args:
            y_true: True labels (0=benign, 1=malignant)
            y_pred: Predicted labels (0=benign, 1=malignant)

        Returns:
            ConfusionMatrix instance
        """
        cm = sk_confusion_matrix(y_true, y_pred, labels=[0, 1])

        # cm format:
        # [[TN, FP],
        #  [FN, TP]]

        return cls(
            true_negative=int(cm[0, 0]),
            false_positive=int(cm[0, 1]),
            false_negative=int(cm[1, 0]),
            true_positive=int(cm[1, 1])
        )

    def total_samples(self) -> int:
        """Get total number of samples."""
        return self.true_positive + self.true_negative + self.false_positive + self.false_negative

    def __str__(self) -> str:
        """String representation of confusion matrix."""
        return (
            f"Confusion Matrix:\n"
            f"                 Predicted\n"
            f"                 Benign  Malignant\n"
            f"Actual Benign      {self.true_negative:4d}    {self.false_positive:4d}\n"
            f"       Malignant   {self.false_negative:4d}    {self.true_positive:4d}"
        )


def calculate_accuracy(cm: ConfusionMatrix) -> float:
    """
    Calculate classification accuracy.

    Accuracy = (TP + TN) / (TP + FP + FN + TN)

    Args:
        cm: Confusion matrix

    Returns:
        Accuracy as percentage (0-100)
    """
    total = cm.total_samples()
    if total == 0:
        return 0.0

    return ((cm.true_positive + cm.true_negative) / total) * 100


def calculate_sensitivity(cm: ConfusionMatrix) -> float:
    """
    Calculate sensitivity (recall, true positive rate).

    Sensitivity = TP / (TP + FN)

    Measures the ability to correctly identify malignant cases.

    Args:
        cm: Confusion matrix

    Returns:
        Sensitivity as percentage (0-100)
    """
    denominator = cm.true_positive + cm.false_negative
    if denominator == 0:
        return 0.0

    return (cm.true_positive / denominator) * 100


def calculate_specificity(cm: ConfusionMatrix) -> float:
    """
    Calculate specificity (true negative rate).

    Specificity = TN / (FP + TN)

    Measures the ability to correctly identify benign cases.

    Args:
        cm: Confusion matrix

    Returns:
        Specificity as percentage (0-100)
    """
    denominator = cm.false_positive + cm.true_negative
    if denominator == 0:
        return 0.0

    return (cm.true_negative / denominator) * 100


def calculate_ppv(cm: ConfusionMatrix) -> float:
    """
    Calculate positive predictive value (precision).

    PPV = TP / (TP + FP)

    Measures the probability that a sample predicted as malignant is actually malignant.

    Args:
        cm: Confusion matrix

    Returns:
        PPV as percentage (0-100)
    """
    denominator = cm.true_positive + cm.false_positive
    if denominator == 0:
        return 0.0

    return (cm.true_positive / denominator) * 100


def calculate_npv(cm: ConfusionMatrix) -> float:
    """
    Calculate negative predictive value.

    NPV = TN / (FN + TN)

    Measures the probability that a sample predicted as benign is actually benign.

    Args:
        cm: Confusion matrix

    Returns:
        NPV as percentage (0-100)
    """
    denominator = cm.false_negative + cm.true_negative
    if denominator == 0:
        return 0.0

    return (cm.true_negative / denominator) * 100


def calculate_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """
    Calculate all classification metrics.

    Args:
        y_true: True labels (0=benign, 1=malignant)
        y_pred: Predicted labels (0=benign, 1=malignant)

    Returns:
        Dictionary containing:
            - accuracy: Classification accuracy (%)
            - sensitivity: Sensitivity/Recall (%)
            - specificity: Specificity (%)
            - ppv: Positive predictive value (%)
            - npv: Negative predictive value (%)
            - tp, tn, fp, fn: Confusion matrix values
    """
    cm = ConfusionMatrix.from_predictions(y_true, y_pred)

    metrics = {
        'accuracy': calculate_accuracy(cm),
        'sensitivity': calculate_sensitivity(cm),
        'specificity': calculate_specificity(cm),
        'ppv': calculate_ppv(cm),
        'npv': calculate_npv(cm),
        'tp': cm.true_positive,
        'tn': cm.true_negative,
        'fp': cm.false_positive,
        'fn': cm.false_negative
    }

    return metrics


def calculate_roc_auc(
    y_true: np.ndarray,
    y_score: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, float]:
    """
    Calculate ROC curve and AUC score.

    Args:
        y_true: True binary labels
        y_score: Target scores (probability estimates or decision function)

    Returns:
        Tuple of (fpr, tpr, auc_score) where:
            fpr: False positive rates
            tpr: True positive rates
            auc_score: Area under the ROC curve
    """
    fpr, tpr, _ = roc_curve(y_true, y_score)
    auc_score = auc(fpr, tpr)

    return fpr, tpr, auc_score


def print_metrics(metrics: Dict[str, float], model_name: str = "Model") -> None:
    """
    Print metrics in a formatted table.

    Args:
        metrics: Dictionary of metrics from calculate_metrics()
        model_name: Name of the model for display
    """
    print(f"\n{'=' * 60}")
    print(f"{model_name} Performance Metrics")
    print(f"{'=' * 60}")
    print(f"Classification Accuracy: {metrics['accuracy']:6.2f}%")
    print(f"Sensitivity (Recall):    {metrics['sensitivity']:6.2f}%")
    print(f"Specificity:             {metrics['specificity']:6.2f}%")
    print(f"Positive Predictive Val: {metrics['ppv']:6.2f}%")
    print(f"Negative Predictive Val: {metrics['npv']:6.2f}%")
    print(f"{'-' * 60}")
    print(f"Confusion Matrix:")
    print(f"  TP: {metrics['tp']:4d}  FP: {metrics['fp']:4d}")
    print(f"  FN: {metrics['fn']:4d}  TN: {metrics['tn']:4d}")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    # Test metrics calculation
    print("Testing metrics calculation...")

    # Example predictions (simulated)
    y_true = np.array([0, 0, 1, 1, 0, 1, 0, 1, 1, 0])
    y_pred = np.array([0, 0, 1, 1, 0, 1, 0, 0, 1, 0])

    # Calculate metrics
    metrics = calculate_metrics(y_true, y_pred)

    # Print results
    print_metrics(metrics, "Test Model")

    # Test confusion matrix
    cm = ConfusionMatrix.from_predictions(y_true, y_pred)
    print(f"\n{cm}")
