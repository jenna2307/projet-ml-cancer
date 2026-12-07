"""Affiche les erreurs de la meilleure expérience MLflow (ticket #12).

MLflow doit tourner (http://localhost:5000 par défaut).

Usage :
    uv run python scripts/analyse_best.py
"""

from __future__ import annotations

import os

import mlflow
import numpy as np
import pandas as pd


def main() -> None:
    mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", "http://localhost:5000"))
    runs = mlflow.search_runs(experiment_names=["cancer-type"], order_by=["metrics.f1_macro DESC"])
    best = runs.iloc[0]
    print(f"Meilleure expérience : {best['tags.mlflow.runName']}")
    print(f"F1 macro = {best['metrics.f1_macro']:.3f} | accuracy = {best['metrics.accuracy']:.3f}")

    cm = mlflow.artifacts.load_dict(f"runs:/{best['run_id']}/confusion_matrix.json")
    short = [label.split(" - ")[0].replace(" cancer", "").replace(" adenocarcinoma", "") for label in cm["labels"]]
    matrix = pd.DataFrame(cm["matrix"], index=short, columns=short)
    values = matrix.to_numpy()

    pd.set_option("display.width", 200)
    print("\nMatrice de confusion (lignes = vrai type, colonnes = type prédit) :")
    print(matrix.to_string())

    per_class = pd.DataFrame({
        "patients": values.sum(axis=1),
        "bien_classes": np.diag(values),
        "rappel": (np.diag(values) / values.sum(axis=1)).round(2),
        "precision": (np.diag(values) / values.sum(axis=0).clip(min=1)).round(2),
    }, index=short).sort_values("rappel")
    print("\nScore par type de cancer :")
    print(per_class.to_string())


if __name__ == "__main__":
    main()
