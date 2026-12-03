"""Pipeline complète : cleaning -> training -> validation -> MLflow.

Utilisée par POST /train et en ligne de commande :

    uv run python -m src.training.pipeline --model random_forest --transformation binary
"""

from __future__ import annotations

import argparse
import logging
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import mlflow
import mlflow.sklearn
import pandas as pd
from mlflow.tracking import MlflowClient

from src.config import Settings, get_settings, get_threshold, load_config
from src.training.cleaning import clean_training_data, select_features
from src.training.features import build_pipeline
from src.training.training import split_data, train
from src.training.validation import compute_metrics, confusion_matrix_dict, should_promote

logger = logging.getLogger(__name__)


@dataclass
class TrainingResult:
    status: str
    run_id: str
    metric_name: str
    metric: float
    threshold: float
    promoted: bool
    model_version: str | None
    approach: str
    transformation: str
    model: str


def run_training(
    config: dict[str, Any] | None = None,
    settings: Settings | None = None,
    data_path: Path | str | None = None,
    overrides: dict[str, Any] | None = None,
) -> TrainingResult:
    settings = settings or get_settings()
    config = config or load_config(settings.config_path)
    train_cfg = {**config["training"], **{k: v for k, v in (overrides or {}).items() if v is not None}}
    val_cfg = config["validation"]
    threshold = get_threshold(config, settings)
    metric_name = val_cfg["metric"]

    data_path = Path(data_path or settings.data_path)
    if not data_path.exists():
        raise FileNotFoundError(
            f"Données introuvables : {data_path}. "
            "Lancez d'abord scripts/get_data.py (voir le README)."
        )

    # Étape 1 : cleaning
    raw = pd.read_csv(data_path)
    df = clean_training_data(raw, config)
    specs = select_features(config, train_cfg["approach"])
    feature_names = [f["name"] for f in specs]

    # Étape 2 : training
    X_train, X_test, y_train, y_test = split_data(df, {**config, "training": train_cfg}, feature_names)
    model_params = train_cfg["models"][train_cfg["model"]]
    pipeline = build_pipeline(
        specs,
        transformation=train_cfg["transformation"],
        model_name=train_cfg["model"],
        model_params=model_params,
        random_state=train_cfg["random_state"],
        k_best=train_cfg["k_best"],
    )

    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
    mlflow.set_experiment(settings.mlflow_experiment)
    run_name = f"{train_cfg['approach']}-{train_cfg['transformation']}-{train_cfg['model']}"

    with mlflow.start_run(run_name=run_name) as run:
        mlflow.log_params({
            "approach": train_cfg["approach"],
            "transformation": train_cfg["transformation"],
            "model": train_cfg["model"],
            "k_best": train_cfg["k_best"],
            "test_size": train_cfg["test_size"],
            "random_state": train_cfg["random_state"],
            "n_features": len(feature_names),
            "n_train": len(X_train),
            "n_test": len(X_test),
            "threshold": threshold,
            **{f"model__{k}": v for k, v in model_params.items()},
        })
        train(pipeline, X_train, y_train)

        # Étape 3 : validation
        y_pred = pipeline.predict(X_test)
        metrics = compute_metrics(y_test, y_pred)
        mlflow.log_metrics(metrics)
        mlflow.log_dict(confusion_matrix_dict(y_test, y_pred), "confusion_matrix.json")
        mlflow.log_dict({"features": specs}, "features.json")

        metric_value = metrics[metric_name]
        promoted = should_promote(metric_value, threshold, val_cfg["direction"])
        mlflow.set_tag("decision", "promoted" if promoted else "rejected")

        model_info = mlflow.sklearn.log_model(
            pipeline,
            name="model",
            input_example=X_train.head(2),
            serialization_format=mlflow.sklearn.SERIALIZATION_FORMAT_CLOUDPICKLE,
        )

    model_version = None
    if promoted:
        version = mlflow.register_model(model_info.model_uri, settings.model_name)
        MlflowClient().set_registered_model_alias(settings.model_name, settings.model_alias, version.version)
        model_version = str(version.version)
        logger.info(
            "Modèle PROMU : %s=%.4f >= seuil %.4f -> version %s, alias %s",
            metric_name, metric_value, threshold, model_version, settings.model_alias,
        )
    else:
        logger.warning(
            "Modèle REFUSÉ : %s=%.4f < seuil %.4f, le modèle actif reste inchangé",
            metric_name, metric_value, threshold,
        )

    return TrainingResult(
        status="promoted" if promoted else "rejected",
        run_id=run.info.run_id,
        metric_name=metric_name,
        metric=metric_value,
        threshold=threshold,
        promoted=promoted,
        model_version=model_version,
        approach=train_cfg["approach"],
        transformation=train_cfg["transformation"],
        model=train_cfg["model"],
    )


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(description="Entraîne un modèle et le promeut s'il passe le seuil.")
    parser.add_argument("--approach", choices=["genetic_only", "genetic_clinical"])
    parser.add_argument("--transformation", choices=["binary", "kbest"])
    parser.add_argument("--model", choices=["logistic_regression", "random_forest"])
    parser.add_argument("--data", help="Chemin du CSV (par défaut DATA_PATH)")
    args = parser.parse_args()
    result = run_training(
        data_path=args.data,
        overrides={"approach": args.approach, "transformation": args.transformation, "model": args.model},
    )
    print(asdict(result))


if __name__ == "__main__":
    main()
