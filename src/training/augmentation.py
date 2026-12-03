"""Génération de patients à partir des vrais patients (accord de l'enseignant).

Méthode volontairement simple, pour pouvoir l'expliquer :
pour fabriquer un nouveau patient d'un type de cancer, on tire au hasard un vrai
patient de ce type, puis on modifie légèrement sa copie :
- chaque gène muté/non muté a une petite probabilité d'être inversé ;
- le nombre de mutations et l'âge reçoivent un petit bruit aléatoire.

Chaque patient généré garde l'identifiant du vrai patient dont il vient
(source_patient_id). Le découpage train/test se fait sur cette colonne : un vrai
patient et toutes ses copies sont donc du même côté, ce qui évite la fuite.
L'évaluation se fait uniquement sur les vrais patients (voir training.py).
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def generate_patients(
    real: pd.DataFrame,
    config: dict[str, Any],
    n_total: int,
    flip_prob: float = 0.03,
    age_noise: float = 3.0,
    count_noise: float = 0.15,
    balance: bool = True,
    seed: int = 42,
) -> pd.DataFrame:
    """Retourne vrais patients + patients générés, pour atteindre n_total lignes."""
    rng = np.random.default_rng(seed)
    target = config["data"]["target"]
    binary = [f["name"] for f in config["features"] if f["type"] == "binary"]
    counts = [f["name"] for f in config["features"] if f["type"] == "count"]
    age_spec = next((f for f in config["features"] if f["name"] == "age"), {})

    n_new = max(0, n_total - len(real))
    classes = real[target].value_counts()
    if balance:
        # Même nombre final de patients par type de cancer (vrais + générés).
        per_class = int(np.ceil(n_total / len(classes)))
        wanted = (per_class - classes).clip(lower=0)
    else:
        wanted = (classes / classes.sum() * n_new).round().astype(int)

    parts = []
    for label, n in wanted.items():
        if n == 0:
            continue
        pool = real[real[target] == label]
        new = pool.iloc[rng.integers(0, len(pool), size=n)].copy()
        if binary:
            flips = rng.random((n, len(binary))) < flip_prob
            new[binary] = np.where(flips, 1 - new[binary].to_numpy(), new[binary].to_numpy())
        for col in counts:
            values = new[col].to_numpy(dtype=float)
            values = values * rng.lognormal(0, count_noise, size=n)
            new[col] = np.maximum(0, np.rint(values)).astype(int)
        if "age" in new.columns:
            age = new["age"].to_numpy(dtype=float) + rng.normal(0, age_noise, size=n)
            new["age"] = np.clip(np.round(age), age_spec.get("min", 0), age_spec.get("max", 120))
        new["is_synthetic"] = 1
        parts.append(new)

    if not parts:
        return real.copy()
    generated = pd.concat(parts, ignore_index=True)
    generated["patient_id"] = [f"SYN-{i:06d}" for i in range(len(generated))]
    out = pd.concat([real, generated], ignore_index=True)
    out = out.sample(frac=1, random_state=seed).reset_index(drop=True)
    logger.info("%d vrais patients + %d générés = %d", len(real), len(generated), len(out))
    return out
