"""Récupère les données d'entraînement dans data/dataset.csv.

    # Vrai jeu de données (à compléter quand il est validé par l'enseignant)
    uv run python scripts/get_data.py --url https://.../dataset.csv

    # Jeu SYNTHÉTIQUE pour tester la chaîne complète sans les vraies données
    uv run python scripts/get_data.py --synthetic

Le jeu synthétique est généré aléatoirement : il ne sert qu'à vérifier que
la pipeline, l'API et Docker fonctionnent. Ses résultats n'ont aucune valeur
scientifique et ne doivent pas être présentés comme tels.
"""

from __future__ import annotations

import argparse
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

DEFAULT_OUTPUT = Path(__file__).resolve().parent.parent / "data" / "dataset.csv"

GENES = ["TP53", "KRAS", "PIK3CA", "APC", "EGFR", "BRAF", "PTEN", "IDH1", "BRCA1", "BRCA2", "CDKN2A", "ARID1A"]

# Probabilité de mutation de chaque gène par type de cancer (valeurs inventées).
PROFILES = {
    "lung": {"TP53": 0.6, "KRAS": 0.35, "EGFR": 0.3, "CDKN2A": 0.25},
    "colorectal": {"APC": 0.75, "KRAS": 0.45, "TP53": 0.5, "PIK3CA": 0.2},
    "breast": {"PIK3CA": 0.45, "TP53": 0.35, "BRCA1": 0.15, "BRCA2": 0.15},
    "glioma": {"IDH1": 0.6, "TP53": 0.45, "PTEN": 0.3, "CDKN2A": 0.3},
    "melanoma": {"BRAF": 0.5, "CDKN2A": 0.35, "PTEN": 0.15},
    "ovary": {"TP53": 0.85, "BRCA1": 0.25, "BRCA2": 0.2, "ARID1A": 0.2},
}
WEIGHTS = {"lung": 0.25, "colorectal": 0.22, "breast": 0.25, "glioma": 0.12, "melanoma": 0.13, "ovary": 0.03}


def make_synthetic(n_patients: int = 1500, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    types = list(WEIGHTS)
    rows = []
    for pid in range(n_patients):
        cancer = rng.choice(types, p=list(WEIGHTS.values()))
        sex = "F" if cancer in {"breast", "ovary"} else rng.choice(["F", "M"])
        age = float(np.clip(rng.normal(62 if cancer != "glioma" else 48, 12), 18, 95))
        smoking = rng.choice(["never", "former", "current"], p=[0.2, 0.35, 0.45] if cancer == "lung" else [0.5, 0.3, 0.2])
        for _ in range(rng.integers(1, 3)):  # 1 ou 2 échantillons par patient
            row = {"patient_id": f"P{pid:05d}", "cancer_type": cancer}
            for gene in GENES:
                p = PROFILES[cancer].get(gene, 0.04)
                row[gene] = int(rng.binomial(1, p) * rng.integers(1, 4))
            row.update(age=round(age, 1), sex=sex, smoking_status=smoking)
            # Colonnes qui révèlent la cible : supprimées par le nettoyage.
            row.update(primary_site=cancer, oncotree_code=cancer[:4].upper())
            rows.append(row)
    df = pd.DataFrame(rows)
    # Quelques défauts réalistes pour tester le nettoyage.
    df.loc[df.sample(frac=0.02, random_state=seed).index, "age"] = np.nan
    df.loc[df.sample(frac=0.01, random_state=seed + 1).index, "smoking_status"] = " "
    df = pd.concat([df, df.sample(frac=0.01, random_state=seed + 2)])
    return df.sample(frac=1, random_state=seed).reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--synthetic", action="store_true", help="Génère un jeu de test synthétique")
    source.add_argument("--url", help="URL du fichier CSV à télécharger")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.synthetic:
        make_synthetic().to_csv(args.output, index=False)
    else:
        urllib.request.urlretrieve(args.url, args.output)
    print(f"Données écrites dans {args.output}")


if __name__ == "__main__":
    main()
