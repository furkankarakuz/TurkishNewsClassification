import numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, accuracy_score, precision_recall_fscore_support


def compute_metrics(eval_pred: tuple[np.ndarray, np.ndarray]) -> dict[str, float]:
    """Compute evaluation metrics from model predictions.

    Reports accuracy along with macro-averaged precision, recall and F1. Macro averaging weights every class equally regardless of its frequency, which makes it more informative than accuracy on imbalanced datasets.

    Args:
        eval_pred: A tuple ``(logits, labels)`` where ``logits`` has shape ``(num_samples, num_classes)`` and ``labels`` has shape ``(num_samples,)``.

    Returns:
        A dictionary with the keys ``"accuracy"``, ``"f1_macro"``, ``"precision_macro"`` and ``"recall_macro"`` mapping to their float values.
    """
    logits, labels = eval_pred
    preds = logits.argmax(axis=-1)
    p, r, f1, _ = precision_recall_fscore_support(labels, preds, average="macro", zero_division=0)
    return {"accuracy": accuracy_score(labels, preds), "f1_macro": f1, "precision_macro": p, "recall_macro": r}


def classification_report_fn(y_true: np.ndarray, y_pred: np.ndarray, label_encoder: LabelEncoder) -> str:
    """Build a text classification report with original string labels.

    Args:
        y_true: Ground-truth labels as encoded integers.
        y_pred: Predicted labels as encoded integers.
        label_encoder: Fitted ``LabelEncoder`` used to map the encoded integers back to their original string labels.

    Returns:
        The formatted classification report as a string.
    """
    # Convert encoded labels back to the original string labels
    y_true_labels = label_encoder.inverse_transform(y_true)
    y_pred_labels = label_encoder.inverse_transform(y_pred)

    return classification_report(y_true_labels, y_pred_labels)
