import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from src.api.main import app
from src.api.model_loader import NoChampionError, get_model_store
from src.db.database import get_session
from src.db.models import Base, Inference
from src.training.cleaning import clean_training_data
from src.training.features import build_pipeline


class FakeStore:
    def __init__(self, model):
        self.model = model

    def get(self):
        if self.model is None:
            raise NoChampionError("Aucun modèle")
        return self.model, "1"

    def current_version(self):
        return "1" if self.model is not None else None

    def is_reachable(self):
        return True


@pytest.fixture(scope="module")
def trained_model(config, synthetic_df):
    df = clean_training_data(synthetic_df, config)
    names = [f["name"] for f in config["features"]]
    pipeline = build_pipeline(
        config["features"], "binary", "logistic_regression", {"max_iter": 2000}, random_state=0
    )
    return pipeline.fit(df[names], df["cancer_type"])


@pytest.fixture
def db_session():
    engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    Base.metadata.create_all(engine)
    Session = sessionmaker(bind=engine, expire_on_commit=False)
    session = Session()
    yield session
    session.close()


@pytest.fixture
def client(trained_model, db_session):
    app.dependency_overrides[get_model_store] = lambda: FakeStore(trained_model)
    app.dependency_overrides[get_session] = lambda: db_session
    with TestClient(app) as c:
        yield c
    app.dependency_overrides.clear()


def test_predict_valid_input_is_saved(client, config, db_session):
    response = client.post("/predict", json=config["example"])
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["model_version"] == "1"
    assert body["prediction"]

    row = db_session.get(Inference, body["inference_id"])
    assert row is not None
    assert row.status == "success"
    assert row.model_version == "1"
    assert row.prediction == body["prediction"]
    assert row.input_data["TP53"] == config["example"]["TP53"]


def test_predict_invalid_input_returns_422(client, config):
    bad = {**config["example"], "TP53": -3, "sex": "inconnu"}
    response = client.post("/predict", json=bad)
    assert response.status_code == 422
    fields = {err["loc"][-1] for err in response.json()["detail"]}
    assert {"TP53", "sex"} <= fields


def test_predict_missing_field_returns_422(client, config):
    incomplete = {k: v for k, v in config["example"].items() if k != "age"}
    assert client.post("/predict", json=incomplete).status_code == 422


def test_predict_without_champion_returns_503(client, config):
    app.dependency_overrides[get_model_store] = lambda: FakeStore(None)
    response = client.post("/predict", json=config["example"])
    assert response.status_code == 503

def test_predict_age_too_high_returns_422(client, config):
    bad = {**config["example"], "age": 300}
    response = client.post("/predict", json=bad)
    assert response.status_code == 422
    fields = {err["loc"][-1] for err in response.json()["detail"]}
    assert "age" in fields


def test_invalid_predict_is_not_saved(client, config, db_session):
    bad = {**config["example"], "age": 300}
    client.post("/predict", json=bad)
    assert db_session.query(Inference).count() == 0