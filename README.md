
# OncoPredict — Prédiction du type de cancer

Application de Machine Learning permettant de prédire le type de cancer à partir des mutations génétiques et des informations cliniques d'un patient, puis de servir le modèle validé via une API et un formulaire web.

Le projet couvre l'ensemble du cycle de vie d'un modèle de Machine Learning : préparation des données, entraînement, comparaison des modèles, validation, déploiement et traçabilité des prédictions.

> Projet universitaire à visée pédagogique et expérimentale. Les résultats ne constituent pas un diagnostic médical.

![Architecture](docs/architecture.png)

| Service | Rôle | Adresse |
|---|---|---|
| `ui` | Formulaire web OncoPredict (FastAPI + Jinja2) | http://localhost:8080 |
| `api` | `POST /train`, `POST /predict`, `GET /health`, `GET /schema` (FastAPI) | http://localhost:8000/docs |
| `mlflow` | Suivi des runs + Model Registry (alias `champion`) | http://localhost:5000 |
| `postgres` | Table `inferences` + métadonnées MLflow | localhost:5432 |
| `jupyter` | Notebooks d'exploration (profil `experiment`) | http://localhost:8888 |

## Prérequis

- [Git](https://git-scm.com/)
- [Docker et Docker Compose](https://www.docker.com/)
- [uv](https://docs.astral.sh/uv/) pour préparer les données et travailler en local (notebooks, tests).
- Une connexion Internet pour télécharger les données et les dépendances lors de la première installation.

### Configuration sous Windows

Docker Desktop nécessite un environnement compatible avec WSL2 et la virtualisation matérielle.

Si nécessaire :

- Activer la virtualisation dans le BIOS.
- Installer ou mettre à jour WSL2.
- Démarrer Docker Desktop.

Vérifier que les outils sont disponibles :

```powershell
git --version
uv --version
docker --version
docker compose version
wsl --version
```

Vérifier également le fonctionnement du moteur Docker :

```powershell
docker ps
```

Sous macOS, utiliser Docker Desktop. Sous Linux, installer Docker Engine et le plugin Docker Compose.

## Démarrage rapide

```bash
git clone https://github.com/jenna2307/projet-ml-cancer.git
cd projet-ml-cancer

# 1. Installer les dépendances Python
uv sync --all-groups

# 2. Données : télécharger le jeu TCGA, faire 1 ligne par patient,
#    puis générer des patients pour atteindre environ 10 000 observations
uv run python scripts/get_data.py --tcga

# 3. Lancer tous les services
docker compose up -d --build
```

Vérifier l'état des services :

```bash
docker compose ps
```

Aucun fichier `.env` n'est obligatoire : les valeurs par défaut suffisent en local.

Pour les modifier, copier `.env.example` vers `.env`.

Sous Windows PowerShell :

```powershell
Copy-Item .env.example .env
```

Sous macOS ou Linux :

```bash
cp .env.example .env
```

Le fichier `.env` ne doit jamais être versionné.

Sans connexion à Hugging Face, `uv run python scripts/get_data.py --synthetic` crée un jeu de démonstration aléatoire (sans valeur scientifique) pour tester la chaîne.

Le formulaire simplifié présenté dans ce README a été conçu pour le jeu de données TCGA.

Lors d'une première installation, aucun modèle champion n'est disponible. Il est donc nécessaire de réaliser un premier entraînement accepté avant d'utiliser le formulaire de prédiction.

## Données

Source : [seq-to-pheno/TCGA-Cancer-Variant-and-Clinical-Data](https://huggingface.co/datasets/seq-to-pheno/TCGA-Cancer-Variant-and-Clinical-Data)
(licence MIT indiquée, données issues de TCGA/ICGC PCAWG). Le fichier contient environ 80 000 lignes, mais une ligne correspond à une protéine mutée d'un échantillon : il n'y a initialement que 428 patients.

`scripts/get_data.py --tcga` :

1. Regroupe les lignes en **une ligne par patient** (`data/patients_reels.csv`) : type de cancer (cible), âge, sexe, nombre de mutations et 0/1 pour les 40 transcrits les plus souvent mutés. Le stade tumoral est exclu dans la configuration retenue.

2. **Génère des patients** à partir des vrais pour atteindre environ 10 000 observations (`data/dataset.csv`), avec l'accord de l'enseignant. Chaque patient généré est une copie légèrement modifiée d'un vrai patient du même type (quelques transcrits inversés, petit bruit sur l'âge et le nombre de mutations), voir `src/training/augmentation.py`.

3. Écrit la liste des variables dans `config/features_auto.yaml` : l'API et le formulaire s'en servent automatiquement.

### Résultats de la préparation des données

| Indicateur | Valeur |
|---|---:|
| Lignes sources | 77 667 |
| Patients réels retenus | 421 |
| Patients générés | 9 581 |
| Total des observations | 10 002 |
| Transcrits génétiques | 40 |
| Variables explicatives | 43 |
| Classes de cancers | 6 |

Pour éviter la fuite de données :

- Les colonnes qui donnent la réponse (`Histology Abbreviation`, `Tumour Grade`) ou qui ne sont connues qu'après le diagnostic (survie, statut vital) sont retirées.
- Le découpage train/test se fait sur `source_patient_id` : un vrai patient et toutes ses copies sont du même côté.
- Le score est calculé **uniquement sur les vrais patients** du jeu de test.

Réglages dans `config/config.yaml`, section `generation`.

## Pipeline d'entraînement

`src/training/` contient les trois étapes :

1. **Cleaning** (`cleaning.py`) : suppression des colonnes de fuite et des doublons, types forcés, valeurs impossibles mises à vide, classes rares regroupées en `autre`.

2. **Training** (`training.py`, `features.py`) : découpage train/test **par patient** (`StratifiedGroupKFold`), Pipeline scikit-learn (transformations + modèle).

3. **Validation** (`validation.py`) : F1 macro comparé au seuil, promotion via l'alias `champion`.

Options comparées (voir `notebooks/02_comparaison_modeles.ipynb`) :

| Axe | Option A | Option B |
|---|---|---|
| Approche (`approach`) | `genetic_only` | `genetic_clinical` |
| Transformation (`transformation`) | `binary` : présence/absence de mutation | `kbest` : comptes standardisés + SelectKBest |
| Modèle (`model`) | `logistic_regression` | `random_forest` |

Ces trois axes permettent de comparer huit combinaisons de Machine Learning.

### Modèle retenu

À l'issue de la comparaison des expériences, la configuration retenue est :

| Paramètre | Valeur |
|---|---|
| Approche | `genetic_clinical` |
| Transformation | `binary` |
| Modèle | `logistic_regression` |
| Pondération des classes | `balanced` |
| Random state | 42 |
| Métrique principale | F1 macro |
| Seuil de validation | 0,75 |
| F1 macro obtenu | 0,8255 |

Le modèle est évalué sur les patients réels du jeu de test. Le F1 macro permet de prendre en compte les performances de chacune des classes.

En ligne de commande :

```bash
uv run python -m src.training.pipeline --approach genetic_only --transformation kbest --model random_forest
```

Cette commande nécessite les services et paramètres de connexion appropriés.

## Interface web — OncoPredict

OncoPredict est une interface web développée avec FastAPI, Jinja2, HTML et CSS permettant d'utiliser le modèle sans manipuler directement les routes de l'API.

L'interface est accessible à l'adresse :

http://localhost:8080

### Fonctionnalités

- Interface responsive et organisation des données en sections cliniques et génétiques.
- Formulaire simplifié aux 15 variables principales.
- Renseignement automatique des 28 variables restantes.
- Listes déroulantes pour les variables catégorielles.
- Boutons de sélection pour les variables binaires (absence ou présence de mutation).
- Chargement automatique d'un exemple.
- Contrôles de saisie dans le navigateur et côté serveur.
- Affichage de la classe prédite et des probabilités associées.
- Visualisation graphique des probabilités des six types de cancers.
- Affichage de la version du modèle et de l'identifiant de l'inférence.
- Gestion des erreurs retournées par l'API.

### Sélection des variables

Le modèle retenu utilise initialement 43 variables : 40 transcrits génétiques, le nombre total de mutations, l'âge et le sexe du patient.

Afin d'améliorer l'ergonomie du formulaire, une analyse de l'importance des variables par permutation (*Permutation Importance*) a été réalisée sur le modèle champion.

Cette méthode consiste à mélanger successivement les valeurs d'une variable et à mesurer la dégradation des performances du modèle. La métrique utilisée pour le classement est la log-loss, qui tient compte des variations des probabilités prédites.

L'analyse a été réalisée sur 336 patients réels appartenant à l'ensemble d'entraînement, avec 10 permutations par variable et une graine aléatoire fixée à 42.

Les 15 variables retenues sont :

| Rang | Variable | Importance |
|---:|---|---:|
| 1 | `n_mutations` | 0,771518 |
| 2 | `sex` | 0,496349 |
| 3 | `ENST00000256474` | 0,218232 |
| 4 | `age` | 0,211675 |
| 5 | `ENST00000301067` | 0,063135 |
| 6 | `ENST00000514944` | 0,032442 |
| 7 | `ENST00000311936` | 0,028275 |
| 8 | `ENST00000382070` | 0,025660 |
| 9 | `ENST00000262367` | 0,025113 |
| 10 | `ENST00000256078` | 0,024995 |
| 11 | `ENST00000445888` | 0,024861 |
| 12 | `ENST00000457599` | 0,020250 |
| 13 | `ENST00000397910` | 0,019181 |
| 14 | `ENST00000526893` | 0,016022 |
| 15 | `ENST00000269305` | 0,015491 |

Ce classement reflète l'importance des variables pour le modèle étudié et non leur importance clinique ou biologique.

Le formulaire affiche ainsi :

- 2 variables cliniques : âge et sexe.
- 13 variables génétiques : nombre total de mutations et 12 transcrits.

Les 28 variables non affichées sont automatiquement renseignées à partir de valeurs de référence calculées sur les données réelles d'entraînement.

Dans la configuration retenue, ces 28 variables sont des indicateurs binaires dont la modalité la plus fréquente est 0.

Ces valeurs sont complétées côté serveur avant l'appel à l'API. Le modèle reçoit donc toujours les 43 variables attendues, sans modification de son pipeline d'entraînement.

### Évaluation du formulaire simplifié

La simplification du formulaire a été évaluée sur les 85 patients réels du jeu de test, en comparant les performances du même modèle avec et sans remplacement des variables masquées.

| Indicateur | Formulaire complet | Formulaire simplifié |
|---|---:|---:|
| Variables à renseigner | 43 | 15 |
| Variables automatisées | 0 | 28 |
| F1 macro | 0,8255 | 0,7729 |
| Log-loss | 0,6913 | 0,8518 |

Résultats complémentaires :

- Réduction du nombre de champs à renseigner : **65,1 %**.
- Diminution du F1 macro : **5,26 points**.
- Proportion de prédictions identiques : **84,71 %**.
- Seuil de référence : **0,75**.

Le formulaire simplifié conserve un F1 macro supérieur au seuil de référence, malgré une diminution des performances.

Cette approche constitue un compromis entre simplicité d'utilisation et performance prédictive. Les valeurs automatiques sont des hypothèses statistiques et non des mesures effectivement réalisées sur le patient.

L'évaluation du formulaire simplifié est distincte de la validation du modèle complet dans MLflow.

### Reproduire la sélection des variables

Le script d'analyse est disponible dans :

` scripts/analyse_formulaire.py `

Pour recalculer la sélection, avec MLflow démarré, un modèle champion disponible et les données correspondantes :

```bash
uv run python -m scripts.analyse_formulaire
```

Le script réalise les opérations suivantes :

1. Chargement du modèle champion depuis MLflow.
2. Reconstruction du découpage train/test.
3. Calcul de l'importance des variables.
4. Sélection des 15 variables principales.
5. Calcul des valeurs par défaut.
6. Comparaison des performances.
7. Export de la configuration.

Lorsque les conditions de validation sont respectées, les résultats sont exportés dans `config/form_features.json`. Dans le cas contraire, le script génère une configuration candidate à examiner.

Le fichier est utilisé par `src/ui/app.py` pour déterminer les variables visibles et les valeurs automatiques.

L'interface prévoit un retour au formulaire complet lorsque la sélection est absente ou incompatible avec les vérifications réalisées.

En cas de modification du modèle champion ou des données, l'analyse doit être relancée afin de vérifier que la sélection reste pertinente.

Après une mise à jour de la configuration, reconstruire le service UI :

```bash
docker compose up -d --build ui
```

### Contrôles de saisie

| Variable | Contrôle |
|---|---|
| Âge | Valeur comprise entre 0 et 120 |
| Sexe | Modalités autorisées par le schéma de l'API |
| Nombre total de mutations | Entier positif ou nul |
| Variables binaires | Valeur 0 ou 1 |
| Champs visibles | Saisie obligatoire |
| Variables numériques | Vérification du type et des bornes |

Les contrôles sont effectués dans le navigateur et côté serveur afin d'empêcher l'envoi de données invalides au modèle.

## Scénario de démonstration

### 1. Entraînement refusé

Depuis la documentation Swagger disponible sur http://localhost:8000/docs, utiliser la route `POST /train` avec :

```json
{
  "transformation": "kbest"
}
```

La transformation T2 (`kbest`) obtient environ 0,45, sous le seuil de 0,75 dans les expériences du projet.

Résultat attendu : `status: rejected`, `promoted: false`.

Un autre scénario de refus a été vérifié avec la configuration suivante :

```json
{
  "approach": "genetic_only",
  "transformation": "binary",
  "model": "random_forest"
}
```

Cette configuration obtient un F1 macro d'environ 0,68.

Sous Windows PowerShell :

```powershell
Invoke-RestMethod -Uri "http://localhost:8000/train" -Method POST -ContentType "application/json" -Body '{"approach":"genetic_only","transformation":"binary","model":"random_forest"}'
```

Sous macOS ou Linux :

```bash
curl -X POST http://localhost:8000/train \
  -H "Content-Type: application/json" \
  -d '{"approach":"genetic_only","transformation":"binary","model":"random_forest"}'
```

Le modèle refusé ne remplace jamais le champion existant.

### 2. Entraînement accepté

Utiliser `POST /train` avec :

```json
{
  "model": "logistic_regression",
  "transformation": "binary",
  "approach": "genetic_clinical"
}
```

Sous Windows PowerShell :

```powershell
Invoke-RestMethod -Uri "http://localhost:8000/train" -Method POST -ContentType "application/json" -Body '{"model":"logistic_regression","transformation":"binary","approach":"genetic_clinical"}'
```

Sous macOS ou Linux :

```bash
curl -X POST http://localhost:8000/train \
  -H "Content-Type: application/json" \
  -d '{"model":"logistic_regression","transformation":"binary","approach":"genetic_clinical"}'
```

Résultat attendu : `status: promoted`, F1 macro d'environ 0,8255, alias `champion`.

Dans un registre initialement vide, le premier modèle accepté porte la version 1.

Si `TRAIN_API_KEY` est configuré, ajouter l'en-tête `X-API-Key` aux requêtes d'entraînement.

### 3. Prédiction depuis OncoPredict

- Ouvrir http://localhost:8080.
- Cliquer sur « Charger un exemple ».
- Vérifier les valeurs renseignées.
- Cliquer sur « Lancer la prédiction ».
- Consulter la classe prédite, les probabilités et la version du modèle.

### 4. Vérification du modèle dans MLflow

Ouvrir http://localhost:5000, puis :

`Model Registry > cancer-type-classifier`

Vérifier la version du modèle et la présence de l'alias `champion`.

### 5. Vérification de la ligne créée en base

```bash
docker compose exec postgres psql -U app -d app -P pager=off -c "SELECT id, created_at, prediction, model_version, status FROM inferences;"
```

Pour vérifier que les 43 variables ont bien été enregistrées :

```bash
docker compose exec postgres psql -U app -d app -P pager=off -c "SELECT prediction, model_version, status, (SELECT count(*) FROM jsonb_object_keys(input_data::jsonb)) AS nb_variables FROM inferences ORDER BY created_at DESC LIMIT 1;"
```

Le seuil se règle avec `MODEL_THRESHOLD` (dans `.env`) : un modèle sous le seuil est enregistré dans MLflow avec le tag `decision=rejected`, mais ne remplace jamais le champion.

## Contrat de l'API

| Route | Entrée | Réponse |
|---|---|---|
| `POST /predict` | JSON avec toutes les variables attendues selon `/schema` | `inference_id`, `prediction`, `probabilities`, `model_version`, `created_at` |
| `POST /train` | `{"approach", "transformation", "model"}` (tous facultatifs) | `status`, `run_id`, `metric_name`, `metric`, `threshold`, `promoted`, `model_version` |
| `GET /health` | – | État de la base, de MLflow et version du champion |
| `GET /schema` | – | Variables attendues (utilisé par le formulaire) |

Codes d'erreur : `422` entrée invalide, `503` aucun modèle validé ou MLflow injoignable, `400` données d'entraînement absentes, `401` clé `X-API-Key` invalide (si `TRAIN_API_KEY` est défini).

`TRAIN_API_KEY` est vide par défaut, donc `/train` est ouvert pour la démo. Les variables de `/predict` sont décrites dans `config/features_auto.yaml` (ou via `GET /schema`).

La documentation interactive de l'API est accessible sur http://localhost:8000/docs.

## Travailler en local avec uv

```bash
uv sync --all-groups
uv run pytest
uv run jupyter lab
```

Pour lancer Jupyter avec Docker :

```bash
docker compose --profile experiment up -d --build
```

Pour ajouter une librairie : `uv add <nom>` (met à jour `pyproject.toml` et `uv.lock`, à commiter).

## Tests

```bash
uv run pytest
```

| Fichier | Ce qui est vérifié |
|---|---|
| `tests/test_cleaning.py` | Règles de nettoyage (fuite, doublons, classes rares, valeurs invalides) |
| `tests/test_validation.py` | Décision au-dessus, en dessous et à la limite du seuil |
| `tests/test_api.py` | `/predict` valide (et ligne créée en base), invalide, sans modèle |
| `tests/test_training.py` | Un entraînement refusé ne remplace pas le champion |
| `tests/test_generation.py` | Une ligne par patient, colonnes de fuite retirées, patients générés, découpage sans fuite |

### Tests fonctionnels du formulaire

| Test réalisé | Résultat |
|---|---|
| Chargement d'un exemple | Validé |
| Affichage des 15 variables principales | Validé |
| Prédiction depuis le formulaire simplifié | Validé |
| Refus d'un âge supérieur à 120 ans | Validé |
| Refus d'un nombre de mutations négatif | Validé |
| Détection d'un champ obligatoire manquant côté serveur | Validé |
| Validation de l'âge côté serveur | Validé |
| Enregistrement des 43 variables dans PostgreSQL | Validé |
| Renseignement automatique des 28 valeurs à zéro | Validé |
| Affichage de la version du modèle et de l'identifiant d'inférence | Validé |

### Test de reproductibilité Docker

Une installation fonctionnelle a été réalisée sous Windows à partir d'un clonage propre du projet, avec un nouvel environnement Python et de nouveaux volumes PostgreSQL et MLflow.

Les étapes suivantes ont été vérifiées :

- Installation des dépendances avec uv.
- Téléchargement et génération du dataset.
- Construction et démarrage des quatre services Docker.
- Entraînement et promotion du modèle.
- Fonctionnement du formulaire simplifié.
- Enregistrement des prédictions dans PostgreSQL.
- Vérification du modèle champion dans MLflow.

| Indicateur | Installation initiale | Nouvelle installation |
|---|---:|---:|
| Patients réels | 421 | 421 |
| Patients générés | 9 581 | 9 581 |
| Total des observations | 10 002 | 10 002 |
| F1 macro du modèle | 0,8255 | 0,8255 |
| Variables visibles | 15 | 15 |
| Variables automatisées | 28 | 28 |
| Prédiction fonctionnelle | Oui | Oui |
| PostgreSQL opérationnel | Oui | Oui |
| Alias champion disponible | Oui | Oui |

Les résultats obtenus confirment la reproductibilité fonctionnelle de la configuration testée.

Le test a été réalisé avec de nouveaux volumes Docker et en réutilisant le cache de construction des images.

## Résolution des problèmes courants

### Le moteur Docker Desktop ne répond pas

Si `docker ps` retourne une erreur liée au moteur Docker Desktop Linux sous Windows :

1. Fermer complètement Docker Desktop.
2. Exécuter :

```powershell
wsl --shutdown
```

3. Relancer Docker Desktop.
4. Vérifier que le moteur est démarré.
5. Exécuter de nouveau :

```bash
docker ps
```

### Aucun modèle champion disponible

Lors d'une première installation, utiliser la route `/train` pour entraîner un modèle et obtenir une première version validée avant d'effectuer une prédiction.

### Ports déjà utilisés

Vérifier les conteneurs actifs :

```bash
docker ps
```

Arrêter les services utilisant les mêmes ports avant de démarrer une nouvelle instance du projet.

### Modifications de l'interface non visibles

Reconstruire le service UI :

```bash
docker compose up -d --build ui
```

Actualiser ensuite la page du navigateur.

### Consulter les logs des services

```bash
docker compose logs --tail=100
```

## Adapter au vrai jeu de données

Tout se règle dans `config/config.yaml` : nom de la cible, colonne patient, colonnes de fuite, liste des variables (type et groupe génétique/clinique) et exemple du formulaire.

Pour le jeu TCGA, les variables générées sont définies dans `config/features_auto.yaml`.

Le schéma de l'API et le formulaire se mettent à jour automatiquement à partir de la configuration.

La sélection simplifiée doit être réévaluée si le jeu de données, les variables ou le modèle champion évoluent.

## Arrêt et remise à zéro

Arrêter les services en conservant les données :

```bash
docker compose stop
```

Redémarrer les services :

```bash
docker compose start
```

Remise à zéro complète :

```bash
docker compose down -v
```

**ATTENTION : cette dernière commande supprime la base PostgreSQL, les runs et les modèles MLflow stockés dans les volumes du projet.**

## Structure du dépôt

```text
config/            Configuration (variables, modèles, seuil)
                   features_auto.yaml : variables générées
                   form_features.json : sélection du formulaire

data/              Données locales, ignorées par Git

docker/            Script d'initialisation PostgreSQL

docs/              Schéma d'architecture

notebooks/         EDA et comparaison des modèles

scripts/           Récupération des données
                   analyse_formulaire.py : importance des variables
                   et évaluation du formulaire simplifié

src/training/      Cleaning, training, validation

src/api/           Application FastAPI et schémas Pydantic

src/ui/            Interface OncoPredict
                   app.py : logique et validation du formulaire
                   templates/ : structure HTML
                   static/ : mise en forme CSS

src/db/            Accès PostgreSQL et table inferences

tests/             Tests locaux
```

## Limites et perspectives

Malgré les performances obtenues, plusieurs limites doivent être prises en compte :

- Le nombre de patients réels reste limité.
- Une grande partie du dataset est constituée d'observations générées.
- Le modèle distingue uniquement les six types de cancers étudiés.
- La simplification du formulaire entraîne une diminution des performances.
- Les valeurs automatiques ne correspondent pas nécessairement aux caractéristiques réelles d'un patient.
- Les résultats n'ont pas fait l'objet d'une validation clinique externe.

Les perspectives d'amélioration comprennent l'utilisation de davantage de données réelles, l'évaluation sur des cohortes indépendantes, l'étude de la calibration des probabilités et l'intégration de méthodes d'explicabilité.

Le modèle est un outil expérimental de classification parmi six types de cancers. Il ne permet pas de déterminer si une personne est atteinte ou non d'un cancer.

## Équipe

| Rôle | Membre |
|---|---|
| Données et EDA | @mmtsg |
| Preprocessing et pipeline | @jenna2307 |
| Modèles, comparaison et MLflow | @ayabensaid81-alt |
| API FastAPI et PostgreSQL | @MajdSalem |
| Formulaire OncoPredict, sélection des variables, Docker, README, architecture et démonstration | @oumamaelhajjami |
