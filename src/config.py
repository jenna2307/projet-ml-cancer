"""Chargement de la configuration : fichier YAML + variables d'environnement."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml
from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = ROOT_DIR / "config" / "config.yaml"


class Settings(BaseSettings):
    """Variables d'environnement (voir .env.example)."""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    config_path: Path = DEFAULT_CONFIG_PATH
    data_path: Path = ROOT_DIR / "data" / "dataset.csv"

    postgres_user: str = "app"
    postgres_password: str = "change_me"
    postgres_db: str = "app"
    postgres_host: str = "localhost"
    postgres_port: int = 5432
    # Si renseignée, remplace l'URL construite à partir des variables POSTGRES_*.
    database_url: str | None = None

    mlflow_tracking_uri: str = "http://localhost:5000"
    mlflow_experiment: str = "cancer-type"
    model_name: str = "cancer-type-classifier"
    model_alias: str = "champion"
    model_threshold: float | None = None

    train_api_key: str | None = None

    @property
    def sqlalchemy_url(self) -> str:
        if self.database_url:
            return self.database_url
        return (
            f"postgresql+psycopg://{self.postgres_user}:{self.postgres_password}"
            f"@{self.postgres_host}:{self.postgres_port}/{self.postgres_db}"
        )


@lru_cache
def get_settings() -> Settings:
    return Settings()


def load_config(path: Path | str | None = None) -> dict[str, Any]:
    """Lit config/config.yaml."""
    path = Path(path) if path else get_settings().config_path
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def get_threshold(config: dict[str, Any], settings: Settings | None = None) -> float:
    """Le seuil vient de MODEL_THRESHOLD s'il est défini, sinon du fichier YAML."""
    settings = settings or get_settings()
    if settings.model_threshold is not None:
        return float(settings.model_threshold)
    return float(config["validation"]["threshold"])
