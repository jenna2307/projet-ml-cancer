"""Pipeline complète avec un MLflow local (SQLite) : promotion et refus."""

import mlflow
import pytest
from mlflow.tracking import MlflowClient

from src.config import Settings
from src.training.pipeline import run_training


@pytest.fixture
def local_mlflow(tmp_path, monkeypatch, synthetic_df):
    monkeypatch.chdir(tmp_path)
    data_path = tmp_path / "dataset.csv"
    synthetic_df.to_csv(data_path, index=False)
    yield tmp_path, data_path
    mlflow.set_tracking_uri(None)


def make_settings(tmp_path, data_path, threshold):
    return Settings(
        mlflow_tracking_uri=f"sqlite:///{tmp_path / 'mlflow.db'}",
        data_path=data_path,
        model_threshold=threshold,
        model_name="test-model",
    )


def test_rejected_model_does_not_replace_champion(local_mlflow, config):
    tmp_path, data_path = local_mlflow
    fast = {"model": "logistic_regression"}

    accepted = run_training(config, make_settings(tmp_path, data_path, 0.0), overrides=fast)
    assert accepted.promoted and accepted.model_version == "1"

    rejected = run_training(config, make_settings(tmp_path, data_path, 1.01), overrides=fast)
    assert not rejected.promoted and rejected.model_version is None

    champion = MlflowClient().get_model_version_by_alias("test-model", "champion")
    assert str(champion.version) == "1"
    assert MlflowClient().get_run(rejected.run_id).data.tags["decision"] == "rejected"


def test_missing_data_raises(tmp_path, config):
    settings = make_settings(tmp_path, tmp_path / "absent.csv", 0.5)
    with pytest.raises(FileNotFoundError):
        run_training(config, settings)
