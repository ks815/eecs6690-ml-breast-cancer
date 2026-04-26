# utils/metrics.py
from sklearn.metrics import confusion_matrix, roc_auc_score

def compute_metrics(y_true, y_pred, y_prob):
    """Compute accuracy, sensitivity, specificity, PPV, NPV, and AUC."""
    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel()

    acc = (tp + tn) / (tp + tn + fp + fn)
    sensitivity = tp / (tp + fn) if (tp + fn) else 0
    specificity = tn / (tn + fp) if (tn + fp) else 0
    ppv = tp / (tp + fp) if (tp + fp) else 0
    npv = tn / (tn + fn) if (tn + fn) else 0

    auc = roc_auc_score(y_true, y_prob)

    return {
        "acc": acc,
        "sensitivity": sensitivity,
        "specificity": specificity,
        "PPV": ppv,
        "NPV": npv,
        "AUC": auc,
        "cm": cm
    }
