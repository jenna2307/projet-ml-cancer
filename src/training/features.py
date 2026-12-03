"""Transformations et modèles : construction de la Pipeline scikit-learn.

Deux stratégies de transformation sont comparées :
- T1 "binary" : présence/absence de mutation pour chaque gène (0/1).
                Le nombre total de mutations est passé au log puis
                standardisé (le binariser donnerait 1 pour tout le monde).
- T2 "kbest"  : toutes les variables génétiques standardisées, puis on
                garde seulement les k plus informatives (SelectKBest).
"""

from __future__ import annotations

from typing import Any

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
import numpy as np
from sklearn.preprocessing import Binarizer, FunctionTransformer, OneHotEncoder, StandardScaler

TRANSFORMATIONS = ("binary", "kbest")
MODELS = ("logistic_regression", "random_forest")
# Nombre total de mutations du patient (voir build_dataset.feature_specs).
TOTAL_MUTATIONS = "n_mutations"


def build_preprocessor(specs: list[dict[str, Any]], transformation: str) -> ColumnTransformer:
    if transformation not in TRANSFORMATIONS:
        raise ValueError(f"Transformation inconnue : {transformation!r}")

    genetic = [f["name"] for f in specs if f["type"] in {"binary", "count"}]
    # Une variable par gène d'un côté, le total de mutations de l'autre.
    genes = [name for name in genetic if name != TOTAL_MUTATIONS]
    counts = [name for name in genetic if name == TOTAL_MUTATIONS]
    numeric = [f["name"] for f in specs if f["type"] == "numeric"]
    categorical = [f["name"] for f in specs if f["type"] == "categorical"]

    zero = ("impute", SimpleImputer(strategy="constant", fill_value=0))
    transformers = []
    if transformation == "binary":
        if genes:
            transformers.append(("genes", Pipeline([zero, ("binarize", Binarizer(threshold=0))]), genes))
        if counts:
            transformers.append((
                "counts",
                Pipeline([zero, ("log", FunctionTransformer(np.log1p)), ("scale", StandardScaler())]),
                counts,
            ))
    elif genes or counts:
        transformers.append(("genetic", Pipeline([zero, ("scale", StandardScaler())]), genes + counts))

    if numeric:
        transformers.append((
            "numeric",
            Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]),
            numeric,
        ))
    if categorical:
        transformers.append((
            "categorical",
            Pipeline([
                ("impute", SimpleImputer(strategy="most_frequent")),
                ("onehot", OneHotEncoder(handle_unknown="ignore")),
            ]),
            categorical,
        ))
    return ColumnTransformer(transformers)


def build_model(name: str, params: dict[str, Any], random_state: int):
    if name == "logistic_regression":
        return LogisticRegression(random_state=random_state, **params)
    if name == "random_forest":
        return RandomForestClassifier(random_state=random_state, **params)
    raise ValueError(f"Modèle inconnu : {name!r}")


def build_pipeline(
    specs: list[dict[str, Any]],
    transformation: str,
    model_name: str,
    model_params: dict[str, Any],
    random_state: int = 42,
    k_best: int = 10,
) -> Pipeline:
    steps = [("preprocess", build_preprocessor(specs, transformation))]
    if transformation == "kbest":
        steps.append(("select", SelectKBest(f_classif, k=k_best)))
    steps.append(("model", build_model(model_name, model_params, random_state)))
    return Pipeline(steps)
