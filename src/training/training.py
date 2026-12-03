"""Étape 2 : découpage des données et entraînement."""

from __future__ import annotations

import logging
from typing import Any

import pandas as pd
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold, train_test_split
from sklearn.pipeline import Pipeline

logger = logging.getLogger(__name__)


def split_data(df: pd.DataFrame, config: dict[str, Any], feature_names: list[str]):
    """Découpe train/test.

    Si une colonne patient existe, un même patient n'apparaît jamais à la fois
    dans le train et dans le test (évite la fuite de données).
    """
    target = config["data"]["target"]
    group = config["data"].get("group_column")
    synthetic = config["data"].get("synthetic_column")
    real_only = config.get("validation", {}).get("evaluate_on_real_only", False)
    test_size = config["training"]["test_size"]
    seed = config["training"]["random_state"]
    X, y = df[feature_names], df[target]

    if group and group in df.columns:
        n_splits = max(2, round(1 / test_size))
        try:
            splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
            train_idx, test_idx = next(splitter.split(X, y, groups=df[group]))
        except ValueError:
            logger.warning("StratifiedGroupKFold impossible, repli sur GroupShuffleSplit")
            splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
            train_idx, test_idx = next(splitter.split(X, y, groups=df[group]))
        if real_only and synthetic and synthetic in df.columns:
            # Le score est calculé sur les vrais patients uniquement.
            test_idx = test_idx[df[synthetic].to_numpy()[test_idx] == 0]
        return X.iloc[train_idx], X.iloc[test_idx], y.iloc[train_idx], y.iloc[test_idx]

    return train_test_split(X, y, test_size=test_size, random_state=seed, stratify=y)


def train(pipeline: Pipeline, X_train: pd.DataFrame, y_train: pd.Series) -> Pipeline:
    pipeline.fit(X_train, y_train)
    return pipeline
