import pandas as pd

from src.training.cleaning import clean_training_data, normalize_features, select_features


def test_leakage_columns_are_removed(config, synthetic_df):
    cleaned = clean_training_data(synthetic_df, config)
    for col in config["data"]["leakage_columns"]:
        assert col not in cleaned.columns


def test_duplicates_are_removed(config, synthetic_df):
    duplicated = pd.concat([synthetic_df, synthetic_df.head(10)])
    assert len(clean_training_data(duplicated, config)) == len(clean_training_data(synthetic_df, config))


def test_rare_classes_are_grouped(config):
    df = pd.DataFrame({
        "patient_id": [f"P{i}" for i in range(25)],
        "cancer_type": ["lung"] * 22 + ["rare"] * 3,
        "TP53": [1] * 25,
    })
    cleaned = clean_training_data(df, config)
    assert set(cleaned["cancer_type"]) == {"lung", "autre"}


def test_invalid_values_become_missing(config):
    df = pd.DataFrame({"TP53": [-1, 2], "age": [200, 50], "sex": ["X", " F "], "smoking_status": ["", "never"]})
    out = normalize_features(df, config["features"])
    assert pd.isna(out.loc[0, "TP53"]) and out.loc[1, "TP53"] == 2
    assert pd.isna(out.loc[0, "age"])
    assert out.loc[0, "sex"] is None and out.loc[1, "sex"] == "F"
    assert out.loc[0, "smoking_status"] is None


def test_select_features_by_approach(config):
    genetic = select_features(config, "genetic_only")
    assert all(f["group"] == "genetic" for f in genetic)
    assert len(select_features(config, "genetic_clinical")) == len(config["features"])
