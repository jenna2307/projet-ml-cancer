"""Récupère les données d'entraînement dans data/dataset.csv.

    # Vrai jeu TCGA + patients générés (10 000 patients au total)
    uv run python scripts/get_data.py --tcga

    # Idem, à partir d'un fichier déjà téléchargé
    uv run python scripts/get_data.py --tcga --input data/raw/protein_sequences_metadata.tsv

    # Jeu de DÉMONSTRATION aléatoire, pour tester la chaîne sans les vraies données
    uv run python scripts/get_data.py --synthetic

Avec --tcga, le script :
1. télécharge le fichier TCGA (une ligne par protéine mutée) dans data/raw/ ;
2. le regroupe en une ligne par patient -> data/patients_reels.csv ;
3. génère des patients à partir des vrais (accord de l'enseignant) pour
   atteindre --n-patients -> data/dataset.csv ;
4. écrit la liste des variables dans config/features_auto.yaml (à commiter).

Le jeu --synthetic est entièrement aléatoire : ses résultats n'ont aucune
valeur scientifique et ne doivent pas être présentés comme tels.
"""

from __future__ import annotations

import argparse
import logging
import sys
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

DEFAULT_OUTPUT = ROOT / "data" / "dataset.csv"
RAW_TSV = ROOT / "data" / "raw" / "protein_sequences_metadata.tsv"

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
            row = {"patient_id": f"P{pid:05d}", "source_patient_id": f"P{pid:05d}", "is_synthetic": 0, "cancer_type": cancer}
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


def build_tcga(args: argparse.Namespace) -> None:
    from src.config import load_config
    from src.training.augmentation import generate_patients
    from src.training.build_dataset import TCGA_URL, build_patient_table, feature_specs, read_raw, write_feature_file

    raw_path = Path(args.input) if args.input else RAW_TSV
    if not raw_path.exists():
        raw_path.parent.mkdir(parents=True, exist_ok=True)
        print(f"Téléchargement de {TCGA_URL} (~190 Mo)...")
        urllib.request.urlretrieve(TCGA_URL, raw_path)

    config = load_config(ROOT / "config" / "config.yaml")
    patients, genes = build_patient_table(
        read_raw(raw_path),
        n_genes=args.n_genes,
        excluded_classes=config["data"].get("excluded_classes"),
        excluded_features=config["data"].get("excluded_features"),
    )
    patients.to_csv(ROOT / "data" / "patients_reels.csv", index=False)

    specs = feature_specs(patients, genes)
    write_feature_file(specs, ROOT / config["features_file"])
    config.update(specs)

    gen = config["generation"]
    dataset = generate_patients(
        patients, config,
        n_total=args.n_patients or gen["n_patients"],
        flip_prob=gen["flip_prob"], age_noise=gen["age_noise"], count_noise=gen["count_noise"],
        balance=gen["balance"], seed=config["training"]["random_state"],
    )
    dataset.to_csv(args.output, index=False)
    print(
        f"{len(patients)} vrais patients + {int(dataset['is_synthetic'].sum())} générés "
        f"= {len(dataset)} patients -> {args.output}"
    )
    print(f"Variables écrites dans {config['features_file']} : pensez à le commiter.")


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--tcga", action="store_true", help="Vrai jeu TCGA + patients générés")
    source.add_argument("--synthetic", action="store_true", help="Jeu de démonstration aléatoire")
    parser.add_argument("--input", help="Fichier TCGA .tsv déjà téléchargé (avec --tcga)")
    parser.add_argument("--n-patients", type=int, help="Nombre total de patients (défaut : config.yaml)")
    parser.add_argument("--n-genes", type=int, default=40, help="Nombre de transcrits retenus (défaut : 40)")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.tcga:
        build_tcga(args)
    else:
        make_synthetic().to_csv(args.output, index=False)
        print(f"Données de démonstration écrites dans {args.output}")


if __name__ == "__main__":
    main()
