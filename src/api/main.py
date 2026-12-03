"""API FastAPI : POST /train, POST /predict, GET /health, GET /schema."""

from __future__ import annotations

import logging
import time
from contextlib import asynccontextmanager
from dataclasses import asdict

import pandas as pd
from fastapi import Depends, FastAPI, Header, HTTPException, status
from sqlalchemy.orm import Session

from src.api.model_loader import ModelStore, NoChampionError, get_model_store
from src.api.schemas import HealthResponse, PredictRequest, PredictResponse, TrainRequest, TrainResponse
from src.config import get_settings, load_config
from src.db.database import get_session, init_db, ping, save_inference
from src.training.cleaning import normalize_features
from src.training.pipeline import run_training

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("api")

CONFIG = load_config()


@asynccontextmanager
async def lifespan(app: FastAPI):
    for attempt in range(10):
        try:
            init_db()
            logger.info("Base de données prête")
            break
        except Exception as exc:  # la base peut démarrer après l'API
            logger.warning("Base indisponible (essai %d/10) : %s", attempt + 1, exc)
            time.sleep(2)
    yield


app = FastAPI(
    title="Prédiction du type de cancer",
    description="Entraînement validé par seuil (MLflow) et prédictions tracées dans PostgreSQL.",
    version="0.1.0",
    lifespan=lifespan,
)


def check_train_key(x_api_key: str | None = Header(default=None)) -> None:
    expected = get_settings().train_api_key
    if expected and x_api_key != expected:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Clé X-API-Key manquante ou invalide.")


@app.get("/health", response_model=HealthResponse)
def health(store: ModelStore = Depends(get_model_store)) -> HealthResponse:
    db_ok = ping()
    mlflow_ok = store.is_reachable()
    return HealthResponse(
        status="ok" if db_ok and mlflow_ok else "degraded",
        database=db_ok,
        mlflow=mlflow_ok,
        model_version=store.current_version() if mlflow_ok else None,
    )


@app.get("/schema")
def schema() -> dict:
    """Variables attendues par /predict (utilisé par le formulaire)."""
    return {"features": CONFIG["features"], "example": CONFIG.get("example", {})}


@app.post("/train", response_model=TrainResponse, dependencies=[Depends(check_train_key)])
def train(request: TrainRequest | None = None) -> TrainResponse:
    overrides = request.model_dump() if request else {}
    try:
        result = run_training(config=CONFIG, overrides=overrides)
    except FileNotFoundError as exc:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, str(exc)) from exc
    except Exception as exc:
        logger.exception("Échec de l'entraînement")
        raise HTTPException(status.HTTP_500_INTERNAL_SERVER_ERROR, f"Échec de l'entraînement : {exc}") from exc
    return TrainResponse(**asdict(result))


@app.post("/predict", response_model=PredictResponse)
def predict(
    request: PredictRequest,  # type: ignore[valid-type]
    store: ModelStore = Depends(get_model_store),
    session: Session = Depends(get_session),
) -> PredictResponse:
    payload = request.model_dump()
    start = time.perf_counter()
    try:
        model, version = store.get()
    except NoChampionError as exc:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, str(exc)) from exc
    except Exception as exc:
        logger.exception("Chargement du modèle impossible")
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "Modèle indisponible (MLflow injoignable ?).") from exc

    try:
        X = normalize_features(pd.DataFrame([payload]), CONFIG["features"])
        if hasattr(model, "feature_names_in_"):
            X = X[list(model.feature_names_in_)]
        prediction = str(model.predict(X)[0])
        probabilities = None
        if hasattr(model, "predict_proba"):
            probabilities = {
                str(label): round(float(p), 4) for label, p in zip(model.classes_, model.predict_proba(X)[0])
            }
    except Exception as exc:
        logger.exception("Erreur pendant la prédiction")
        save_inference(
            session, input_data=payload, prediction=None, model_version=version, status="error",
            latency_ms=(time.perf_counter() - start) * 1000, error_message=str(exc),
        )
        raise HTTPException(status.HTTP_500_INTERNAL_SERVER_ERROR, "La prédiction a échoué.") from exc

    row = save_inference(
        session, input_data=payload, prediction=prediction, model_version=version, status="success",
        latency_ms=(time.perf_counter() - start) * 1000,
    )
    return PredictResponse(
        inference_id=row.id,
        prediction=prediction,
        probabilities=probabilities,
        model_version=version,
        created_at=row.created_at,
    )
