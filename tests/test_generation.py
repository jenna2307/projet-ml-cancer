import pandas as pd
import pytest

from fake_tcga import make_fake_tcga
from src.training.augmentation import generate_patients
from src.training.build_dataset import build_patient_table, feature_specs
from src.training.cleaning import clean_training_data
from src.training.training import split_data


@pytest.fixture(scope="module")
def tcga(config):
    raw = make_fake_tcga()
    patients, genes = build_patient_table(raw, n_genes=15)
    cfg = {**config, **feature_specs(patients, genes)}
    return raw, patients, genes, cfg


def test_one_row_per_patient(tcga):
    raw, patients, genes, _ = tcga
    assert len(patients) == raw["aliquot_id"].nunique()
    assert patients["patient_id"].is_unique
    assert len(genes) == 15
    assert set(patients[genes].stack().unique()) <= {0, 1}


def test_leaking_columns_are_not_kept(tcga):
    _, patients, _, _ = tcga
    for col in ["Histology Abbreviation", "Tumour Grade", "Donor Survival Time", "Donor Vital Status"]:
        assert col not in patients.columns


def test_generation_reaches_target_and_keeps_origin(tcga):
    _, patients, _, cfg = tcga
    data = generate_patients(patients, cfg, n_total=1200, seed=0)
    assert len(data) >= 1200
    generated = data[data["is_synthetic"] == 1]
    real_ids = set(patients["patient_id"])
    # Chaque patient généré vient d'un vrai patient du même type de cancer.
    assert set(generated["source_patient_id"]) <= real_ids
    origin_type = patients.set_index("patient_id")["cancer_type"]
    assert (generated["source_patient_id"].map(origin_type) == generated["cancer_type"]).all()
    assert data["patient_id"].is_unique


def test_split_has_no_leak_and_tests_on_real_patients(tcga):
    _, patients, _, cfg = tcga
    data = clean_training_data(generate_patients(patients, cfg, n_total=1200, seed=0), cfg)
    names = [f["name"] for f in cfg["features"]]
    X_train, X_test, _, _ = split_data(data, cfg, names)
    train_sources = set(data.loc[X_train.index, "source_patient_id"])
    test_sources = set(data.loc[X_test.index, "source_patient_id"])
    assert not train_sources & test_sources
    assert (data.loc[X_test.index, "is_synthetic"] == 0).all()
    assert len(X_test) > 0


def test_excluded_classes_and_features():
    raw = make_fake_tcga()
    patients, genes = build_patient_table(
        raw, n_genes=10, excluded_classes=["Ovarian Cancer - AU"], excluded_features=["stage"]
    )
    assert "Ovarian Cancer - AU" not in set(patients["cancer_type"])
    assert "stage" not in patients.columns
    names = [f["name"] for f in feature_specs(patients, genes)["features"]]
    assert "stage" not in names and "age" in names
