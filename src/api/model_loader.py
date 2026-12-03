"""Chargement du modèle actif (alias MLflow "champion")."""

from __future__ import annotations

import logging
import threading
from typing import Any

import mlflow
import mlflow.sklearn
from mlflow.exceptions import MlflowException
from mlflow.tracking import MlflowClient

from src.config import Settings, get_settings

logger = logging.getLogger(__name__)


class NoChampionError(RuntimeError):
    """Aucun modèle n'a encore passé le seuil de validation."""


class ModelStore:
    """Garde en mémoire le modèle champion et le recharge si l'alias change."""

    def __init__(self, settings: Settings | None = None):
        self.settings = settings or get_settings()
        self._lock = threading.Lock()
        self._model: Any = None
        self._version: str | None = None

    def _client(self) -> MlflowClient:
        mlflow.set_tracking_uri(self.settings.mlflow_tracking_uri)
        return MlflowClient()

    def current_version(self) -> str | None:
        try:
            mv = self._client().get_model_version_by_alias(self.settings.model_name, self.settings.model_alias)
            return str(mv.version)
        except MlflowException:
            return None

    def get(self) -> tuple[Any, str]:
        version = self.current_version()
        if version is None:
            raise NoChampionError(
                f"Aucun modèle '{self.settings.model_alias}' disponible. Lancez d'abord POST /train."
            )
        with self._lock:
            if version != self._version:
                uri = f"models:/{self.settings.model_name}@{self.settings.model_alias}"
                logger.info("Chargement du modèle %s (version %s)", uri, version)
                self._model = mlflow.sklearn.load_model(uri)
                self._version = version
            return self._model, self._version

    def is_reachable(self) -> bool:
        try:
            self._client().search_experiments(max_results=1)
            return True
        except Exception:
            return False


_store: ModelStore | None = None


def get_model_store() -> ModelStore:
    global _store
    if _store is None:
        _store = ModelStore()
    return _store
