"""Étape 3 : validation du modèle et décision de promotion."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score


def compute_metrics(y_true, y_pred) -> dict[str, float]:
    return {
        "f1_macro": float(f1_score(y_true, y_pred, average="macro")),
        "accuracy": float(accuracy_score(y_true, y_pred)),
    }


def confusion_matrix_dict(y_true, y_pred) -> dict[str, Any]:
    labels = sorted(set(np.asarray(y_true)) | set(np.asarray(y_pred)))
    matrix = confusion_matrix(y_true, y_pred, labels=labels)
    return {"labels": [str(label) for label in labels], "matrix": matrix.tolist()}


def should_promote(metric_value: float, threshold: float, direction: str = "maximize") -> bool:
    """Règle du cahier des charges.

    - métrique à maximiser (F1, accuracy) : promu si metric >= seuil
    - métrique à minimiser (RMSE, MAE)    : promu si metric <= seuil
    """
    if direction == "maximize":
        return metric_value >= threshold
    if direction == "minimize":
        return metric_value <= threshold
    raise ValueError(f"direction doit valoir 'maximize' ou 'minimize', pas {direction!r}")
