
"""Interface web OncoPredict : formulaire de prédiction simplifié."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates


# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
ROOT_DIR = BASE_DIR.parents[1]

API_URL = os.getenv(
    "API_URL", "http://localhost:8000"
).rstrip("/")

FEATURES_PATH = ROOT_DIR / "config" / "form_features.json"

app = FastAPI(title="OncoPredict")

app.mount(
    "/static",
    StaticFiles(directory=BASE_DIR / "static"),
    name="static"
)

templates = Jinja2Templates(
    directory=BASE_DIR / "templates"
)


# ============================================================
# COMMUNICATION AVEC L'API
# ============================================================

def fetch_schema() -> dict[str, Any]:
    """Récupère les variables attendues par l'API."""

    response = httpx.get(
        f"{API_URL}/schema",
        timeout=10
    )

    response.raise_for_status()

    return response.json()


# ============================================================
# SELECTION DES VARIABLES
# ============================================================

def load_selection(
    features: list[dict[str, Any]]
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Charge la sélection validée ou utilise le formulaire complet."""

    try:
        with FEATURES_PATH.open(encoding="utf-8") as file:
            selection = json.load(file)

        selected = selection["selected_features"]
        defaults = selection["default_values"]
        metrics = selection["metrics"]

        available = {
            feature["name"] for feature in features
        }

        # Vérifier la cohérence de la sélection.
        if not 10 <= len(selected) <= 15:
            return features, {}

        if len(set(selected)) != len(selected):
            return features, {}

        if set(selected) & set(defaults):
            return features, {}

        if set(selected) | set(defaults) != available:
            return features, {}

        # Vérifier le seuil de performance.
        if metrics["f1_reduced"] < metrics["threshold"]:
            return features, {}

        # Vérifier l'identité du modèle champion.
        health_response = httpx.get(
            f"{API_URL}/health",
            timeout=10
        )
        health_response.raise_for_status()

        health = health_response.json()

        current_version = health.get("model_version")

        if current_version is not None:
            if str(current_version) != str(
                selection["model_version"]
            ):
                return features, {}

        # Conserver l'ordre du classement d'importance.
        feature_mapping = {
            feature["name"]: feature
            for feature in features
        }

        visible_features = [
            feature_mapping[name]
            for name in selected
        ]

        return visible_features, defaults

    except (
        OSError,
        ValueError,
        KeyError,
        TypeError,
        httpx.HTTPError
    ):
        return features, {}


# ============================================================
# VALIDATION DES VALEURS
# ============================================================

def convert_value(
    raw: Any,
    spec: dict[str, Any]
) -> Any:
    """Vérifie et convertit une valeur selon le schéma API."""

    name = spec["name"]
    field_type = spec["type"]

    labels = {
        "age": "Âge du patient",
        "sex": "Sexe du patient",
        "n_mutations": "Nombre total de mutations"
    }

    label = labels.get(name, name)

    if raw is None or str(raw).strip() == "":
        raise ValueError(
            f"Le champ {label} est obligatoire."
        )

    if field_type == "categorical":

        value = str(raw).strip()
        choices = [
            str(choice)
            for choice in spec.get("choices", [])
        ]

        if choices and value not in choices:
            raise ValueError(
                f"Valeur non autorisée pour {label}."
            )

        return value

    if field_type in {"binary", "count", "numeric"}:

        try:
            value = float(raw)

        except (ValueError, TypeError):
            raise ValueError(
                f"{label} doit être une valeur numérique."
            )

        if not math.isfinite(value):
            raise ValueError(
                f"{label} doit être une valeur finie."
            )

        if field_type == "binary":

            if value not in (0, 1):
                raise ValueError(
                    f"{label} doit valoir 0 ou 1."
                )

        elif field_type == "count":

            if value < 0 or not value.is_integer():
                raise ValueError(
                    f"{label} doit être un entier positif ou nul."
                )

        minimum = spec.get("min")
        maximum = spec.get("max")

        if minimum is not None and value < minimum:
            raise ValueError(
                f"{label} doit être supérieur ou égal à {minimum}."
            )

        if maximum is not None and value > maximum:
            raise ValueError(
                f"{label} doit être inférieur ou égal à {maximum}."
            )

        if field_type in {"binary", "count"}:
            return int(value)

        return value

    return str(raw).strip()


# ============================================================
# CONSTRUCTION DU PAYLOAD
# ============================================================

def to_payload(
    form: dict[str, Any],
    features: list[dict[str, Any]],
    defaults: dict[str, Any]
) -> dict[str, Any]:
    """Reconstruit les données complètes attendues par le modèle."""

    payload = {}

    for spec in features:

        name = spec["name"]

        if name in defaults:

            # Les valeurs masquées sont définies côté serveur.
            raw = defaults[name]

        else:

            raw = form.get(name)

        payload[name] = convert_value(raw, spec)

    return payload


# ============================================================
# MESSAGES D'ERREUR
# ============================================================

def readable_error(
    response: httpx.Response
) -> str:
    """Transforme les erreurs de l'API en messages lisibles."""

    try:
        detail = response.json().get("detail")

    except ValueError:
        return f"Erreur API {response.status_code}"

    if isinstance(detail, list):

        messages = []

        for error in detail:

            location = ".".join(
                map(str, error.get("loc", [])[1:])
            )

            message = error.get(
                "msg", "Valeur invalide"
            )

            messages.append(
                f"{location} : {message}"
            )

        return " ; ".join(messages)

    return str(
        detail or f"Erreur API {response.status_code}"
    )


# ============================================================
# AFFICHAGE DU FORMULAIRE
# ============================================================

@app.get("/", response_class=HTMLResponse)
def form(request: Request, example: bool = False):

    context: dict[str, Any] = {
        "features": [],
        "values": {},
        "total_features": 0,
        "hidden_count": 0,
        "simplified": False
    }

    try:

        schema = fetch_schema()

        all_features = schema["features"]

        visible_features, defaults = load_selection(
            all_features
        )

        context.update({
            "features": visible_features,
            "values": schema.get("example", {}) if example else {},
            "total_features": len(all_features),
            "hidden_count": len(defaults),
            "simplified": bool(defaults)
        })

    except httpx.HTTPError:

        context["error"] = (
            "L'API est injoignable. "
            "Vérifiez que les services Docker fonctionnent."
        )

    return templates.TemplateResponse(
        request,
        "index.html",
        context
    )


# ============================================================
# SOUMISSION DU FORMULAIRE
# ============================================================

@app.post("/", response_class=HTMLResponse)
async def submit(request: Request):

    form_data = dict(await request.form())

    context: dict[str, Any] = {
        "features": [],
        "values": form_data,
        "total_features": 0,
        "hidden_count": 0,
        "simplified": False
    }

    try:

        schema = fetch_schema()

        all_features = schema["features"]

        visible_features, defaults = load_selection(
            all_features
        )

        context.update({
            "features": visible_features,
            "total_features": len(all_features),
            "hidden_count": len(defaults),
            "simplified": bool(defaults)
        })

        # Reconstruire les 43 variables avant l'appel API.
        payload = to_payload(
            form_data,
            all_features,
            defaults
        )

        response = httpx.post(
            f"{API_URL}/predict",
            json=payload,
            timeout=30
        )

        if response.status_code == 200:

            context["result"] = response.json()

        else:

            context["error"] = readable_error(
                response
            )

    except ValueError as error:

        context["error"] = str(error)

    except httpx.HTTPError:

        context["error"] = (
            "L'API est injoignable. "
            "Vérifiez que les services Docker fonctionnent."
        )

    return templates.TemplateResponse(
        request,
        "index.html",
        context
    )
