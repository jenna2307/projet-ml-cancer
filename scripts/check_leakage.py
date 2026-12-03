"""Vérifie qu'il n'y a pas de fuite de données (ticket #10).

Quatre contrôles sur data/dataset.csv :
1. aucun patient d'origine n'est à la fois dans l'entraînement et dans le test ;
2. le test ne contient que des vrais patients ;
3. aucune colonne interdite (leakage_columns) n'est utilisée comme variable ;
4. aucune variable ne devine à elle seule le type de cancer
   (sur les vrais patients, seuil 90 % de bonnes réponses).

Usage :
    uv run python scripts/check_leakage.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import load_config  # noqa: E402
from src.training.cleaning import clean_training_data  # noqa: E402
from src.training.training import split_data  # noqa: E402

SUSPECT = 0.90


def single_variable_scores(real: pd.DataFrame, features: list[str], target: str) -> pd.Series:
    """Part de bonnes réponses si on devine le type de cancer avec une seule variable.

    Pour chaque valeur de la variable, on répond le type de cancer le plus
    fréquent. Les variables continues (âge, nombre de mutations) sont coupées
    en 10 tranches.
    """
    scores = {}
    for name in features:
        col = real[name]
        if pd.api.types.is_numeric_dtype(col) and col.nunique() > 10:
            col = pd.qcut(col, 10, duplicates="drop")
        table = pd.crosstab(col, real[target])
        scores[name] = table.max(axis=1).sum() / len(real)
    return pd.Series(scores).sort_values(ascending=False)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", default="data/dataset.csv")
    args = parser.parse_args()

    config = load_config()
    data_cfg = config["data"]
    target, group, synthetic = data_cfg["target"], data_cfg["group_column"], data_cfg["synthetic_column"]
    df = clean_training_data(pd.read_csv(args.data), config)
    features = [f["name"] for f in config["features"]]
    problems = 0

    def check(ok: bool, message: str) -> None:
        nonlocal problems
        problems += not ok
        print(f"[{'OK' if ok else 'PROBLÈME'}] {message}")

    X_train, X_test, _, _ = split_data(df, config, features)
    train_sources = set(df.loc[X_train.index, group])
    test_sources = set(df.loc[X_test.index, group])
    common = train_sources & test_sources
    check(not common, f"1. Patients d'origine dans le train ET le test : {len(common)}")

    n_fake_in_test = int((df.loc[X_test.index, synthetic] == 1).sum())
    check(n_fake_in_test == 0, f"2. Patients générés dans le test : {n_fake_in_test} (sur {len(X_test)})")

    forbidden = sorted(set(features) & set(data_cfg.get("leakage_columns", []) + ["stage"]))
    check(not forbidden, f"3. Colonnes interdites utilisées comme variables : {forbidden or 'aucune'}")

    real = df[df[synthetic] == 0]
    baseline = real[target].value_counts(normalize=True).max()
    scores = single_variable_scores(real, features, target)
    suspects = scores[scores >= SUSPECT]
    check(suspects.empty, f"4. Variables qui devinent seules le type de cancer (>= {SUSPECT:.0%}) : "
                          f"{list(suspects.index) or 'aucune'}")
    print(f"   Pour comparer : en répondant toujours le cancer le plus fréquent, on a {baseline:.0%}.")
    print("   Les 5 variables les plus fortes seules :")
    for name, score in scores.head(5).items():
        print(f"     {name:<20} {score:.0%}")

    print()
    print("Aucune fuite détectée." if problems == 0 else f"{problems} problème(s) à regarder.")


if __name__ == "__main__":
    main()
