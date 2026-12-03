# Prédiction du type de cancer — application de Machine Learning en production

Prédire le type de cancer d'un patient à partir de ses mutations génétiques et de ses
informations cliniques, puis servir le modèle validé via une API et un formulaire web.

![Architecture](docs/architecture.png)

| Service | Rôle | Adresse |
|---|---|---|
| `ui` | Formulaire web (FastAPI + Jinja) | http://localhost:8080 |
| `api` | `POST /train`, `POST /predict`, `GET /health` (FastAPI) | http://localhost:8000/docs |
| `mlflow` | Suivi des runs + Model Registry (alias `champion`) | http://localhost:5000 |
| `postgres` | Table `inferences` + métadonnées MLflow | localhost:5432 |
| `jupyter` | Notebooks d'exploration (profil `experiment`) | http://localhost:8888 |

## Prérequis

- Docker et Docker Compose
- [uv](https://docs.astral.sh/uv/) pour travailler en local (notebooks, tests)

## Démarrage rapide

```bash
git clone https://github.com/jenna2307/projet-ml-cancer.git
cd projet-ml-cancer

# 1. Données (le vrai jeu, ou un jeu synthétique pour tester la chaîne)
uv run python scripts/get_data.py --synthetic
#    ou : uv run python scripts/get_data.py --url <URL du CSV>

# 2. Lancer tous les services
docker compose up --build
```

Aucun fichier `.env` n'est obligatoire : les valeurs par défaut suffisent en local.
Pour les changer : `cp .env.example .env`, puis modifier `.env` (jamais versionné).

> Le jeu synthétique est généré aléatoirement. Il sert uniquement à vérifier que la
> pipeline, l'API et Docker fonctionnent ; ses résultats n'ont aucune valeur scientifique.

## Scénario de démonstration

```bash
# 1. Entraînement refusé : le seuil est trop haut pour ce modèle
curl -X POST localhost:8000/train -H "Content-Type: application/json" \
     -d '{"model": "random_forest"}'
#   -> "status": "rejected", "promoted": false, aucun modèle actif

# 2. Entraînement accepté
curl -X POST localhost:8000/train -H "Content-Type: application/json" \
     -d '{"model": "logistic_regression", "approach": "genetic_only"}'
#   -> "status": "promoted", "model_version": "1", alias champion

# 3. Prédiction : ouvrir http://localhost:8080, cliquer sur « Remplir avec un exemple », puis « Prédire »

# 4. Version MLflow utilisée : http://localhost:5000 > Models > cancer-type-classifier

# 5. Ligne créée en base
docker compose exec postgres psql -U app -d app \
  -c "SELECT id, created_at, prediction, model_version, status FROM inferences;"
```

Le seuil se règle avec `MODEL_THRESHOLD` (dans `.env`) : un modèle sous le seuil est
enregistré dans MLflow avec le tag `decision=rejected`, mais ne remplace jamais le champion.

## Contrat de l'API

| Route | Entrée | Réponse |
|---|---|---|
| `POST /predict` | JSON avec toutes les variables de `config/config.yaml` | `inference_id`, `prediction`, `probabilities`, `model_version`, `created_at` |
| `POST /train` | `{"approach", "transformation", "model"}` (tous facultatifs) | `status`, `run_id`, `metric_name`, `metric`, `threshold`, `promoted`, `model_version` |
| `GET /health` | – | état de la base, de MLflow et version du champion |
| `GET /schema` | – | variables attendues (utilisé par le formulaire) |

Codes d'erreur : `422` entrée invalide, `503` aucun modèle validé ou MLflow injoignable,
`400` données d'entraînement absentes, `401` clé `X-API-Key` invalide (si `TRAIN_API_KEY` est défini).

## Pipeline d'entraînement

`src/training/` contient les trois étapes :

1. **Cleaning** (`cleaning.py`) : suppression des colonnes de fuite et des doublons, types
   forcés, valeurs impossibles mises à vide, classes rares regroupées en `autre`.
2. **Training** (`training.py`, `features.py`) : découpage train/test **par patient**
   (`StratifiedGroupKFold`), Pipeline scikit-learn (transformations + modèle).
3. **Validation** (`validation.py`) : F1 macro comparé au seuil, promotion via l'alias `champion`.

Options comparées (voir `notebooks/02_comparaison_modeles.ipynb`) :

| Axe | Option A | Option B |
|---|---|---|
| Approche (`approach`) | `genetic_only` | `genetic_clinical` |
| Transformation (`transformation`) | `binary` : présence/absence de mutation | `kbest` : comptes standardisés + SelectKBest |
| Modèle (`model`) | `logistic_regression` | `random_forest` |

En ligne de commande :

```bash
uv run python -m src.training.pipeline --approach genetic_only --transformation kbest --model random_forest
```

## Travailler en local avec uv

```bash
uv sync --all-groups            # installe les dépendances (même uv.lock que Docker)
uv run pytest                   # lance les tests
uv run jupyter lab              # notebooks (ou : docker compose --profile experiment up)
```

Pour ajouter une librairie : `uv add <nom>` (met à jour `pyproject.toml` et `uv.lock`, à commiter).

## Tests

```bash
uv run pytest
```

| Fichier | Ce qui est vérifié |
|---|---|
| `tests/test_cleaning.py` | règles de nettoyage (fuite, doublons, classes rares, valeurs invalides) |
| `tests/test_validation.py` | décision au-dessus, en dessous et à la limite du seuil |
| `tests/test_api.py` | `/predict` valide (et ligne créée en base), invalide, sans modèle |
| `tests/test_training.py` | un entraînement refusé ne remplace pas le champion |

Vérification complète à faire avant la livraison : `docker compose up --build` depuis un clone propre.

## Adapter au vrai jeu de données

Tout se règle dans `config/config.yaml` : nom de la cible, colonne patient, colonnes de fuite,
liste des variables (type et groupe génétique/clinique) et exemple du formulaire.
Le schéma de l'API et le formulaire se mettent à jour automatiquement.

## Remise à zéro

```bash
docker compose down -v   # ATTENTION : supprime la base, les runs et les modèles MLflow
```

## Structure du dépôt

```
config/            configuration (variables, modèles, seuil)
data/              données locales, ignorées par Git
docker/            script d'initialisation PostgreSQL
docs/              schéma d'architecture
notebooks/         EDA et comparaison des modèles
scripts/           récupération des données
src/training/      cleaning, training, validation
src/api/           application FastAPI et schémas Pydantic
src/ui/            formulaire (templates Jinja, CSS)
src/db/            accès PostgreSQL et table inferences
tests/             tests locaux
```

## Équipe

| Rôle | Membre |
|---|---|
| Données et EDA | @mmtsg |
| Preprocessing et pipeline | @jenna2307 |
| Modèles, comparaison et MLflow | @ayabensaid81-alt |
| API FastAPI et PostgreSQL | @MajdSalem |
| Formulaire, Docker, README et démo | @oumamaelhajjami |
