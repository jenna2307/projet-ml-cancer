"""Schémas Pydantic : validation des entrées et des réponses de l'API.

Le schéma d'entrée de /predict est construit à partir de la liste des
variables de config/config.yaml : changer de jeu de données ne demande
donc pas de modifier ce fichier.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, create_model

from src.config import load_config


def _field_for(spec: dict[str, Any]) -> tuple[Any, Any]:
    ftype = spec["type"]
    if ftype == "binary":
        return int, Field(ge=0, le=1, description="0 = absent, 1 = présent")
    if ftype == "count":
        return int, Field(ge=0, description="Nombre de mutations")
    if ftype == "numeric":
        return float, Field(ge=spec.get("min"), le=spec.get("max"))
    if ftype == "categorical":
        return Literal[tuple(spec["choices"])], Field()
    raise ValueError(f"Type de variable inconnu : {ftype!r}")


def build_predict_request(config: dict[str, Any]) -> type[BaseModel]:
    fields = {spec["name"]: _field_for(spec) for spec in config["features"]}
    example = config.get("example")
    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={"examples": [example]} if example else None,
    )
    return create_model("PredictRequest", __config__=model_config, **fields)


PredictRequest = build_predict_request(load_config())


class PredictResponse(BaseModel):
    inference_id: str
    prediction: str
    probabilities: dict[str, float] | None = None
    model_version: str
    created_at: datetime


class TrainRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", protected_namespaces=())

    approach: Literal["genetic_only", "genetic_clinical"] | None = None
    transformation: Literal["binary", "kbest"] | None = None
    model: Literal["logistic_regression", "random_forest"] | None = None


class TrainResponse(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    status: Literal["promoted", "rejected"]
    run_id: str
    metric_name: str
    metric: float
    threshold: float
    promoted: bool
    model_version: str | None
    approach: str
    transformation: str
    model: str


class HealthResponse(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    status: Literal["ok", "degraded"]
    database: bool
    mlflow: bool
    model_version: str | None
