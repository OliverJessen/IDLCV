"""Classification metrics for proposal crops (task 2.4).

Note: this measures how well single proposals are classified, not detection
quality (that is AP after NMS, Task 3). Because ~97 % of validation proposals
are background, plain accuracy is misleading (always answering "background"
already scores ~97 %), so balanced accuracy, per-class recall, precision/F1
and the area under the precision-recall curve are reported too.
"""
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def classification_metrics(labels, probs, threshold=0.5):
    labels = np.asarray(labels).astype(int)
    probs = np.asarray(probs, dtype=np.float64)
    preds = (probs >= threshold).astype(int)

    tp = int(((preds == 1) & (labels == 1)).sum())
    tn = int(((preds == 0) & (labels == 0)).sum())
    fp = int(((preds == 1) & (labels == 0)).sum())
    fn = int(((preds == 0) & (labels == 1)).sum())

    recall_pos = tp / max(tp + fn, 1)        # pothole accuracy
    recall_neg = tn / max(tn + fp, 1)        # background accuracy
    precision = tp / max(tp + fp, 1)
    f1 = 2 * precision * recall_pos / max(precision + recall_pos, 1e-12)

    both_classes = len(np.unique(labels)) == 2
    return {
        "threshold": threshold,
        "num_samples": int(len(labels)),
        "num_pothole": int((labels == 1).sum()),
        "num_background": int((labels == 0).sum()),
        "accuracy": (tp + tn) / max(len(labels), 1),
        "balanced_accuracy": 0.5 * (recall_pos + recall_neg),
        "pothole_accuracy": recall_pos,
        "background_accuracy": recall_neg,
        "precision": precision,
        "f1": f1,
        "pr_auc": float(average_precision_score(labels, probs)) if both_classes else float("nan"),
        "roc_auc": float(roc_auc_score(labels, probs)) if both_classes else float("nan"),
        "majority_baseline_accuracy": max((labels == 0).mean(), (labels == 1).mean()) if len(labels) else 0.0,
        "confusion_matrix": [[tn, fp], [fn, tp]],  # rows: true bg / pothole, cols: predicted bg / pothole
    }
