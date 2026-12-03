"""Compare les deux transformations (T1 binary, T2 kbest) avec les deux modèles.

Sans MLflow : c'est un test rapide pour choisir la transformation (ticket #9).
Chaque combinaison est évaluée par validation croisée en 5 morceaux :
- un patient généré reste toujours du même côté que le vrai patient
  dont il est la copie (groupes = source_patient_id) ;
- le score est calculé sur les vrais patients seulement.

Usage :
    uv run python scripts/compare_transformations.py
    uv run python scripts/compare_transformations.py --approach genetic_only
"""

from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import load_config  # noqa: E402
from src.training.cleaning import clean_training_data, select_features  # noqa: E402
from src.training.features import MODELS, TRANSFORMATIONS, build_pipeline  # noqa: E402


def compare(df: pd.DataFrame, config: dict, approach: str, n_splits: int = 5) -> pd.DataFrame:
    data_cfg, train_cfg = config["data"], config["training"]
    target, group, synthetic = data_cfg["target"], data_cfg["group_column"], data_cfg["synthetic_column"]
    specs = select_features(config, approach)
    names = [f["name"] for f in specs]
    X, y, groups = df[names], df[target], df[group]
    is_real = df[synthetic].to_numpy() == 0
    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=train_cfg["random_state"])
    folds = list(splitter.split(X, y, groups=groups))

    rows = []
    for transformation in TRANSFORMATIONS:
        for model in MODELS:
            scores = []
            for train_idx, test_idx in folds:
                test_idx = test_idx[is_real[test_idx]]
                pipeline = build_pipeline(
                    specs, transformation, model, train_cfg["models"][model],
                    random_state=train_cfg["random_state"], k_best=train_cfg["k_best"],
                )
                pipeline.fit(X.iloc[train_idx], y.iloc[train_idx])
                pred = pipeline.predict(X.iloc[test_idx])
                scores.append(f1_score(y.iloc[test_idx], pred, average="macro"))
            rows.append({
                "transformation": transformation, "modele": model,
                "f1_macro_moyen": round(float(np.mean(scores)), 3),
                "ecart_type": round(float(np.std(scores)), 3),
            })
            print(f"  fini : {transformation} + {model}")
    return pd.DataFrame(rows).sort_values("f1_macro_moyen", ascending=False)


def main() -> None:
    warnings.filterwarnings("ignore")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", default="data/dataset.csv")
    parser.add_argument("--approach", choices=["genetic_only", "genetic_clinical"])
    args = parser.parse_args()

    config = load_config()
    approach = args.approach or config["training"]["approach"]
    df = clean_training_data(pd.read_csv(args.data), config)
    n_real = int((df[config["data"]["synthetic_column"]] == 0).sum())
    print(f"{len(df)} patients ({n_real} vrais), approche {approach}, k_best={config['training']['k_best']}")
    result = compare(df, config, approach)
    print()
    print(result.to_string(index=False))


if __name__ == "__main__":
    main()
