"""Étape 1 : nettoyage des données.

Ce code est utilisé à la fois par les notebooks, par la pipeline
d'entraînement et par l'API au moment de la prédiction.
"""

from __future__ import annotations

import logging
from typing import Any

import pandas as pd

logger = logging.getLogger(__name__)

NUMERIC_TYPES = {"binary", "count", "numeric"}


def select_features(config: dict[str, Any], approach: str) -> list[dict[str, Any]]:
    """Retourne les variables utilisées par une approche.

    - genetic_only     : approche 1, données génétiques uniquement
    - genetic_clinical : approche 2, données génétiques + cliniques
    """
    features = config["features"]
    if approach == "genetic_only":
        return [f for f in features if f["group"] == "genetic"]
    if approach == "genetic_clinical":
        return list(features)
    raise ValueError(f"Approche inconnue : {approach!r}")


def normalize_features(df: pd.DataFrame, specs: list[dict[str, Any]]) -> pd.DataFrame:
    """Met chaque variable au bon type, sans supprimer de ligne.

    - variables numériques : conversion en nombre, valeurs impossibles -> NaN
    - variables catégorielles : texte nettoyé (espaces), valeurs hors liste -> NaN
    Les valeurs manquantes sont ensuite traitées par la Pipeline scikit-learn.
    """
    out = pd.DataFrame(index=df.index)
    for spec in specs:
        name, ftype = spec["name"], spec["type"]
        col = df[name] if name in df.columns else pd.Series(pd.NA, index=df.index)
        if ftype in NUMERIC_TYPES:
            col = pd.to_numeric(col, errors="coerce").astype(float)
            if ftype in {"binary", "count"}:
                col = col.where(col >= 0)
            if ftype == "binary":
                col = col.where(col.isin([0, 1]) | col.isna())
            if "min" in spec:
                col = col.where((col >= spec["min"]) | col.isna())
            if "max" in spec:
                col = col.where((col <= spec["max"]) | col.isna())
        elif ftype == "categorical":
            col = col.astype("string").str.strip()
            col = col.where(col != "")
            if spec.get("choices"):
                col = col.where(col.isin(spec["choices"]))
            col = col.astype(object).where(col.notna(), None)
        else:
            raise ValueError(f"Type de variable inconnu : {ftype!r} ({name})")
        out[name] = col
    return out


def clean_training_data(df: pd.DataFrame, config: dict[str, Any]) -> pd.DataFrame:
    """Nettoie le jeu d'entraînement complet (cible et colonne patient comprises)."""
    data_cfg = config["data"]
    target, group = data_cfg["target"], data_cfg.get("group_column")
    synthetic = data_cfg.get("synthetic_column")
    n_start = len(df)

    df = df.drop(columns=[c for c in data_cfg.get("leakage_columns", []) if c in df.columns])
    # Doublons exacts uniquement parmi les vrais patients : deux patients générés
    # identiques sont possibles et voulus.
    if synthetic and synthetic in df.columns:
        is_real = df[synthetic].fillna(0).astype(int) == 0
        df = pd.concat([df[is_real].drop_duplicates(), df[~is_real]])
    else:
        df = df.drop_duplicates()
    df = df[df[target].notna()].copy()
    df[target] = df[target].astype(str).str.strip().str.lower()

    # Regroupement des classes trop rares pour être apprises correctement.
    counts = df[target].value_counts()
    rare = counts[counts < data_cfg.get("min_class_count", 0)].index
    if len(rare):
        df.loc[df[target].isin(rare), target] = data_cfg.get("rare_class_label", "autre")

    features = normalize_features(df, config["features"])
    keep = [target] + [c for c in (group, synthetic) if c and c in df.columns]
    cleaned = pd.concat([features, df[keep]], axis=1).reset_index(drop=True)

    logger.info(
        "Nettoyage : %d lignes -> %d lignes, %d classes",
        n_start, len(cleaned), cleaned[target].nunique(),
    )
    return cleaned
