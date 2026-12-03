# Image unique pour les services api, ui, mlflow et jupyter.
FROM python:3.12-slim AS base

RUN pip install --no-cache-dir "uv==0.11.*"

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PROJECT_ENVIRONMENT=/opt/venv \
    PATH="/opt/venv/bin:$PATH" \
    PYTHONUNBUFFERED=1

WORKDIR /app

# Dépendances d'abord (mise en cache), à partir du même uv.lock que les étudiants.
COPY pyproject.toml uv.lock ./

# Image de production : sans outils de développement ni Jupyter.
FROM base AS app
RUN uv sync --frozen --no-dev --no-install-project
COPY . .
EXPOSE 8000
CMD ["uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000"]

# Image d'expérimentation : ajoute JupyterLab, matplotlib et seaborn.
FROM base AS jupyter
RUN uv sync --frozen --group notebook --no-install-project
COPY . .
EXPOSE 8888
CMD ["sh", "-c", "jupyter lab --ip=0.0.0.0 --port=8888 --no-browser --allow-root --IdentityProvider.token=${JUPYTER_TOKEN}"]
