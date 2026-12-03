"""Connexion à PostgreSQL et enregistrement des inférences."""

from __future__ import annotations

from collections.abc import Iterator
from functools import lru_cache
from typing import Any

from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker

from src.config import get_settings
from src.db.models import Base, Inference


@lru_cache
def get_engine() -> Engine:
    return create_engine(get_settings().sqlalchemy_url, pool_pre_ping=True)


def get_sessionmaker(engine: Engine | None = None) -> sessionmaker[Session]:
    return sessionmaker(bind=engine or get_engine(), expire_on_commit=False)


def init_db(engine: Engine | None = None) -> None:
    """Crée la table inferences si elle n'existe pas (appelé au démarrage de l'API)."""
    Base.metadata.create_all(engine or get_engine())


def ping(engine: Engine | None = None) -> bool:
    try:
        with (engine or get_engine()).connect() as conn:
            conn.execute(text("SELECT 1"))
        return True
    except Exception:
        return False


def get_session() -> Iterator[Session]:
    session = get_sessionmaker()()
    try:
        yield session
    finally:
        session.close()


def save_inference(
    session: Session,
    *,
    input_data: dict[str, Any],
    prediction: str | None,
    model_version: str | None,
    status: str,
    latency_ms: float | None = None,
    error_message: str | None = None,
) -> Inference:
    row = Inference(
        input_data=input_data,
        prediction=prediction,
        model_version=model_version,
        status=status,
        latency_ms=latency_ms,
        error_message=error_message,
    )
    session.add(row)
    session.commit()
    session.refresh(row)
    return row


if __name__ == "__main__":
    init_db()
    print("Table inferences prête.")
