"""Transformations et modèles : construction de la Pipeline scikit-learn.

Deux stratégies de transformation sont comparées :
- T1 "binary" : présence/absence de mutation pour chaque gène
- T2 "kbest"  : comptes de mutations standardisés + sélection des k
                variables les plus informatives (SelectKBest)
"""

from __future__ import annotations

from typing import Any

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import Binarizer, OneHotEncoder, StandardScaler

TRANSFORMATIONS = ("binary", "kbest")
MODELS = ("logistic_regression", "random_forest")


def build_preprocessor(specs: list[dict[str, Any]], transformation: str) -> ColumnTransformer:
    if transformation not in TRANSFORMATIONS:
        raise ValueError(f"Transformation inconnue : {transformation!r}")

    genetic = [f["name"] for f in specs if f["type"] in {"binary", "count"}]
    numeric = [f["name"] for f in specs if f["type"] == "numeric"]
    categorical = [f["name"] for f in specs if f["type"] == "categorical"]

    if transformation == "binary":
        genetic_steps = [
            ("impute", SimpleImputer(strategy="constant", fill_value=0)),
            ("binarize", Binarizer(threshold=0)),
        ]
    else:
        genetic_steps = [
            ("impute", SimpleImputer(strategy="constant", fill_value=0)),
            ("scale", StandardScaler()),
        ]

    transformers = []
    if genetic:
        transformers.append(("genetic", Pipeline(genetic_steps), genetic))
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
