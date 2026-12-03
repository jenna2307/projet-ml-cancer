"""Faux fichier au format TCGA (mêmes colonnes) pour tester sans télécharger."""

import numpy as np
import pandas as pd

TYPES = [
    "Liver Cancer - RIKEN, JP", "Malignant Lymphoma - DE", "Pancreatic Cancer - AU",
    "Ovarian Cancer - AU", "Renal Cell Cancer - EU", "Esophageal Adenocarcinoma - UK",
]


def make_fake_tcga(n_patients: int = 60, n_transcripts: int = 200, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    transcripts = [f"ENST{i:011d}" for i in range(n_transcripts)]
    rows = []
    for p in range(n_patients):
        cancer = TYPES[p % len(TYPES)]
        k = TYPES.index(cancer)
        # Chaque type a ses transcrits « préférés » pour créer un signal.
        weights = np.ones(n_transcripts)
        weights[k * 10:(k + 1) * 10] = 25
        chosen = rng.choice(transcripts, size=rng.integers(20, 40), replace=False, p=weights / weights.sum())
        for t in chosen:
            wild = "MKT" + "A" * int(rng.integers(5, 20))
            mutated = wild if rng.random() < 0.1 else wild[:-1] + "V"
            rows.append({
                "aliquot_id": f"aliq-{p:04d}", "transcript_id": t,
                "mutated_protein": mutated, "wildtype_protein": wild,
                "wgs_aliquot_id": f"wgs-{p:04d}", "Cancer Type": cancer,
                "Cancer Stage": rng.choice(["1", "2", "3", "unknown"]),
                "Donor Survival Time": 500.0, "Donor Vital Status": "alive",
                "Donor Age at Diagnosis": float(rng.integers(30, 85)),
                "Tumour Grade": "G2", "Donor Sex": rng.choice(["male", "female"]),
                "Histology Abbreviation": cancer[:5],
            })
    return pd.DataFrame(rows)
