"""Interface web : formulaire de saisie qui appelle l'API."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

BASE_DIR = Path(__file__).resolve().parent
API_URL = os.getenv("API_URL", "http://localhost:8000").rstrip("/")

app = FastAPI(title="Formulaire de prédiction")
app.mount("/static", StaticFiles(directory=BASE_DIR / "static"), name="static")
templates = Jinja2Templates(directory=BASE_DIR / "templates")


def fetch_schema() -> dict[str, Any]:
    response = httpx.get(f"{API_URL}/schema", timeout=10)
    response.raise_for_status()
    return response.json()


def to_payload(form: dict[str, str], features: list[dict[str, Any]]) -> dict[str, Any]:
    """Convertit les champs texte du formulaire dans les types attendus par l'API."""
    payload: dict[str, Any] = {}
    for spec in features:
        raw = (form.get(spec["name"]) or "").strip()
        if raw == "":
            payload[spec["name"]] = None
        elif spec["type"] in {"binary", "count"}:
            payload[spec["name"]] = int(float(raw))
        elif spec["type"] == "numeric":
            payload[spec["name"]] = float(raw)
        else:
            payload[spec["name"]] = raw
    return payload


def readable_error(response: httpx.Response) -> str:
    try:
        detail = response.json().get("detail")
    except ValueError:
        return f"Erreur {response.status_code}"
    if isinstance(detail, list):  # erreurs de validation Pydantic (422)
        return " ; ".join(f"{'.'.join(map(str, e['loc'][1:]))} : {e['msg']}" for e in detail)
    return str(detail)


@app.get("/", response_class=HTMLResponse)
def form(request: Request, example: bool = False):
    try:
        schema = fetch_schema()
    except httpx.HTTPError:
        return templates.TemplateResponse(
            request, "index.html",
            {"features": [], "values": {}, "error": "L'API est injoignable. Vérifiez que le service api tourne."},
        )
    values = schema["example"] if example else {}
    return templates.TemplateResponse(request, "index.html", {"features": schema["features"], "values": values})


@app.post("/", response_class=HTMLResponse)
async def submit(request: Request):
    form_data = dict(await request.form())
    context: dict[str, Any] = {"values": form_data}
    try:
        features = fetch_schema()["features"]
        context["features"] = features
        payload = to_payload(form_data, features)
        response = httpx.post(f"{API_URL}/predict", json=payload, timeout=30)
        if response.status_code == 200:
            context["result"] = response.json()
        else:
            context["error"] = readable_error(response)
    except ValueError:
        context["error"] = "Une valeur numérique n'est pas valide."
    except httpx.HTTPError:
        context.setdefault("features", [])
        context["error"] = "L'API est injoignable. Vérifiez que le service api tourne."
    return templates.TemplateResponse(request, "index.html", context)
