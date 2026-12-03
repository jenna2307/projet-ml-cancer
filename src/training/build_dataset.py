"""Construction du tableau « une ligne par patient » à partir du fichier TCGA.

Fichier source (Hugging Face, seq-to-pheno/TCGA-Cancer-Variant-and-Clinical-Data) :
une ligne = une protéine mutée d'un échantillon (aliquot_id), soit ~80 000 lignes
pour 428 échantillons. On regroupe ces lignes pour obtenir un patient par ligne :

- cancer_type : la cible (colonne "Cancer Type")
- age, sex, stage : les informations cliniques connues au diagnostic
- n_mutations : nombre de protéines mutées du patient
- une colonne 0/1 par transcrit parmi les plus souvent mutés

Les colonnes qui révèlent la réponse (histologie, grade) ou qui ne sont connues
qu'après le diagnostic (survie, statut vital) ne sont pas reprises.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

logger = logging.getLogger(__name__)

TCGA_URL = (
    "https://huggingface.co/datasets/seq-to-pheno/TCGA-Cancer-Variant-and-Clinical-Data"
    "/resolve/main/protein_sequences_metadata.tsv"
)

RAW_COLUMNS = {
    "patient": "aliquot_id",
    "transcript": "transcript_id",
    "mutated": "mutated_protein",
    "wildtype": "wildtype_protein",
    "target": "Cancer Type",
    "age": "Donor Age at Diagnosis",
    "sex": "Donor Sex",
    "stage": "Cancer Stage",
}


def read_raw(path: Path | str) -> pd.DataFrame:
    usecols = list(RAW_COLUMNS.values())
    return pd.read_csv(path, sep="\t", usecols=usecols, dtype=str)


def _clean_text(series: pd.Series, missing: str = "unknown") -> pd.Series:
    out = series.astype("string").str.strip().str.lower()
    return out.where(out.notna() & (out != "") & (out != "nan"), missing).astype(str)


def build_patient_table(
    raw: pd.DataFrame,
    n_genes: int = 40,
    excluded_classes: list[str] | None = None,
    excluded_features: list[str] | None = None,
) -> tuple[pd.DataFrame, list[str]]:
    """Retourne (tableau patients, liste des transcrits retenus).

    excluded_classes  : types de cancer retirés (voir data.excluded_classes)
    excluded_features : variables cliniques retirées (voir data.excluded_features)
    """
    c = RAW_COLUMNS
    raw = raw.dropna(subset=[c["patient"], c["target"]]).copy()
    raw[c["target"]] = raw[c["target"]].str.strip()
    if excluded_classes:
        raw = raw[~raw[c["target"]].isin(excluded_classes)]
    raw["is_mutated"] = raw[c["mutated"]].fillna("") != raw[c["wildtype"]].fillna("")
    mutated = raw[raw["is_mutated"]]

    # Informations cliniques : identiques sur toutes les lignes d'un même patient.
    clinical = raw.groupby(c["patient"]).agg(
        cancer_type=(c["target"], "first"),
        age=(c["age"], "first"),
        sex=(c["sex"], "first"),
        stage=(c["stage"], "first"),
    )
    clinical["age"] = pd.to_numeric(clinical["age"], errors="coerce")
    clinical["sex"] = _clean_text(clinical["sex"])
    clinical["stage"] = _clean_text(clinical["stage"])
    clinical["cancer_type"] = clinical["cancer_type"].str.strip()

    n_mutations = mutated.groupby(c["patient"]).size().rename("n_mutations")

    # Transcrits mutés chez le plus grand nombre de patients (sans regarder la cible).
    patients_per_transcript = mutated.groupby(c["transcript"])[c["patient"]].nunique()
    genes = patients_per_transcript.sort_values(ascending=False).head(n_genes).index.tolist()
    presence = (
        mutated[mutated[c["transcript"]].isin(genes)]
        .assign(value=1)
        .pivot_table(index=c["patient"], columns=c["transcript"], values="value", aggfunc="max", fill_value=0)
        .reindex(columns=genes, fill_value=0)
    )

    clinical = clinical.drop(columns=[f for f in (excluded_features or []) if f in clinical.columns])
    table = clinical.join(n_mutations).join(presence)
    table["n_mutations"] = table["n_mutations"].fillna(0).astype(int)
    table[genes] = table[genes].fillna(0).astype(int)
    table = table.reset_index().rename(columns={c["patient"]: "patient_id"})
    table.insert(1, "source_patient_id", table["patient_id"])
    table.insert(2, "is_synthetic", 0)

    logger.info(
        "%d lignes -> %d patients, %d types de cancer, %d transcrits retenus",
        len(raw), len(table), table["cancer_type"].nunique(), len(genes),
    )
    return table, genes


def feature_specs(table: pd.DataFrame, genes: list[str]) -> dict[str, Any]:
    """Liste des variables et exemple de formulaire, au format de config.yaml."""
    ages = table["age"].dropna() if "age" in table.columns else pd.Series(dtype=float)
    features = [{"name": g, "type": "binary", "group": "genetic"} for g in genes]
    features.append({"name": "n_mutations", "type": "count", "group": "genetic"})
    # Exemple neutre (valeurs les plus fréquentes), pas un vrai patient.
    example: dict[str, Any] = {g: 0 for g in genes}
    example["n_mutations"] = int(table["n_mutations"].median())
    if "age" in table.columns:
        features.append({"name": "age", "type": "numeric", "group": "clinical", "min": 0, "max": 120})
        example["age"] = float(round(ages.median())) if len(ages) else 60.0
    for name in ("sex", "stage"):
        if name in table.columns:
            choices = sorted(table[name].unique().tolist())
            features.append({"name": name, "type": "categorical", "group": "clinical", "choices": choices})
            example[name] = table[name].mode().iat[0]
    return {"features": features, "example": example}


def write_feature_file(specs: dict[str, Any], path: Path | str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    header = (
        "# Fichier généré par scripts/get_data.py --tcga : ne pas modifier à la main.\n"
        "# Il décrit les variables attendues par le modèle, l'API et le formulaire.\n"
    )
    with open(path, "w", encoding="utf-8") as f:
        f.write(header)
        yaml.safe_dump(specs, f, allow_unicode=True, sort_keys=False)
