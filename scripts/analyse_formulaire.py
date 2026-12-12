
"""Sélection des variables principales du formulaire OncoPredict."""

import json
from pathlib import Path

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
import yaml

from sklearn.inspection import permutation_importance
from sklearn.metrics import f1_score, log_loss

from src.training.training import split_data


# ============================================================
# 1. CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

N_FEATURES = 15
RANDOM_STATE = 42

mlflow.set_tracking_uri("http://localhost:5000")

with open(ROOT / "config/config.yaml", encoding="utf-8") as f:
    config = yaml.safe_load(f)


# ============================================================
# 2. CHARGEMENT DU MODELE CHAMPION
# ============================================================

print("\n[1/7] Chargement du modèle champion...")

client = mlflow.MlflowClient()

version = client.get_model_version_by_alias(
    "cancer-type-classifier", "champion"
)

model = mlflow.sklearn.load_model(
    f"models:/cancer-type-classifier/{version.version}"
)

feature_names = list(
    model.named_steps["preprocess"].feature_names_in_
)

classes = list(model.classes_)

print(f"Version : {version.version}")
print(f"Nombre de variables : {len(feature_names)}")


# ============================================================
# 3. CHARGEMENT ET DECOUPAGE DES DONNEES
# ============================================================

print("\n[2/7] Chargement des données...")

df = pd.read_csv(ROOT / "data/dataset.csv")

numeric_columns = [
    name for name in feature_names
    if pd.api.types.is_numeric_dtype(df[name])
]

for name in numeric_columns:
    df[name] = df[name].astype("float64")

X_train, X_test, y_train, y_test = split_data(
    df,
    config,
    feature_names
)

# Harmonisation des libellés avec ceux du modèle.
class_mapping = {
    str(label).strip().lower(): label
    for label in classes
}

def normalize_labels(y):
    normalized = (
        y.astype(str)
        .str.strip()
        .str.lower()
        .map(class_mapping)
    )

    if normalized.isna().any():
        raise ValueError(
            "Certaines classes ne correspondent pas au modèle."
        )

    return normalized

y_train = normalize_labels(y_train)
y_test = normalize_labels(y_test)

print(f"Observations train : {len(X_train)}")
print(f"Observations test : {len(X_test)}")

# Patients réels du jeu d'entraînement.
synthetic_column = config["data"].get("synthetic_column")

if synthetic_column in df.columns:

    real_mask = df.loc[
        X_train.index, synthetic_column
    ].eq(0)

    X_selection = X_train.loc[real_mask].copy()
    y_selection = y_train.loc[real_mask].copy()

else:
    X_selection = X_train.copy()
    y_selection = y_train.copy()

if X_selection.empty:
    raise ValueError("Aucune observation pour la sélection.")

print(
    f"Observations pour le classement : "
    f"{len(X_selection)}"
)


# ============================================================
# 4. VERIFICATION DU MODELE
# ============================================================

print("\n[3/7] Vérification des performances de référence...")

pred_selection = model.predict(X_selection)
pred_full = model.predict(X_test)

f1_selection = f1_score(
    y_selection,
    pred_selection,
    average="macro",
    zero_division=0
)

f1_full = f1_score(
    y_test,
    pred_full,
    average="macro",
    zero_division=0
)

print(f"F1 macro train réel : {f1_selection:.4f}")
print(f"F1 macro test complet : {f1_full:.4f}")

print("\nDistribution des prédictions :")
print(pd.Series(pred_full).value_counts())

# Vérification avec la métrique enregistrée dans MLflow.
run = client.get_run(version.run_id)
reference_f1 = run.data.metrics.get("f1_macro")

if reference_f1 is not None:

    print(f"F1 enregistré dans MLflow : {reference_f1:.4f}")

    if abs(f1_full - reference_f1) > 0.001:
        raise ValueError(
            "Le F1 recalculé ne correspond pas au F1 MLflow. "
            "Vérifier le dataset et le découpage."
        )

else:
    print("Métrique de référence MLflow non retrouvée.")


# ============================================================
# 5. IMPORTANCE DES VARIABLES PAR PERMUTATION
# ============================================================

print("\n[4/7] Calcul de l'importance des variables...")

def negative_log_loss(estimator, X, y):

    probabilities = estimator.predict_proba(X)

    return -log_loss(
        y,
        probabilities,
        labels=estimator.classes_
    )

importance = permutation_importance(
    model,
    X_selection,
    y_selection,
    scoring=negative_log_loss,
    n_repeats=10,
    random_state=RANDOM_STATE,
    n_jobs=1
)

ranking = pd.DataFrame({
    "variable": feature_names,
    "importance": importance.importances_mean,
    "ecart_type": importance.importances_std
})

ranking = ranking.sort_values(
    "importance",
    ascending=False
).reset_index(drop=True)

ranking.index = ranking.index + 1

print("\nCLASSEMENT DES VARIABLES")
print(ranking.to_string())

if np.allclose(ranking["importance"], 0):
    raise ValueError(
        "Toutes les importances sont nulles. "
        "Le classement ne peut pas être utilisé."
    )

selected_features = (
    ranking.head(N_FEATURES)["variable"].tolist()
)

hidden_features = [
    name for name in feature_names
    if name not in selected_features
]

print("\n15 VARIABLES PRINCIPALES")

for i, name in enumerate(selected_features, start=1):
    print(f"{i:02d}. {name}")


# ============================================================
# 6. VALEURS PAR DEFAUT
# ============================================================

print("\n[5/7] Calcul des valeurs par défaut...")

defaults = {}

for name in hidden_features:

    series = X_selection[name].dropna()

    if series.empty:
        raise ValueError(
            f"Aucune valeur disponible pour {name}"
        )

    if name == "n_mutations":
        value = int(round(series.median()))

    elif name == "age":
        value = float(series.median())

    elif name.startswith("ENST"):
        value = int(series.mode().iloc[0])

    else:
        value = series.mode().iloc[0]

    if isinstance(value, np.generic):
        value = value.item()

    defaults[name] = value

print("\nVALEURS PAR DEFAUT")

for name, value in defaults.items():
    print(f"{name} : {value}")


# ============================================================
# 7. COMPARAISON DES PERFORMANCES
# ============================================================

print("\n[6/7] Comparaison des performances...")

X_test_reduced = X_test.copy()

for name, value in defaults.items():
    X_test_reduced[name] = value

# Conversion après remplacement des valeurs.
# Évite le retour involontaire au format int64.
for name in numeric_columns:
    X_test_reduced[name] = (
        X_test_reduced[name].astype("float64")
    )

pred_reduced = model.predict(X_test_reduced)

f1_reduced = f1_score(
    y_test,
    pred_reduced,
    average="macro",
    zero_division=0
)

loss_full = log_loss(
    y_test,
    model.predict_proba(X_test),
    labels=classes
)

loss_reduced = log_loss(
    y_test,
    model.predict_proba(X_test_reduced),
    labels=classes
)

agreement = float(
    np.mean(pred_full == pred_reduced)
)

threshold = config["validation"]["threshold"]

print("\n" + "=" * 55)
print("RESULTATS DE LA SIMPLIFICATION DU FORMULAIRE")
print("=" * 55)

print(f"Variables initiales : {len(feature_names)}")
print(f"Variables visibles : {len(selected_features)}")
print(f"Variables masquées : {len(hidden_features)}")

print(f"\nF1 macro complet : {f1_full:.4f}")
print(f"F1 macro simplifié : {f1_reduced:.4f}")

print(
    f"Écart de F1 : "
    f"{(f1_reduced - f1_full) * 100:+.2f} points"
)

print(f"\nLog-loss complète : {loss_full:.4f}")
print(f"Log-loss simplifiée : {loss_reduced:.4f}")

print(
    f"Prédictions identiques : "
    f"{agreement * 100:.2f} %"
)

print(f"Seuil configuré : {threshold:.2f}")

if f1_reduced >= threshold:
    print("Résultat : seuil respecté.")
else:
    print("Résultat : seuil non atteint.")

print("=" * 55)


# ============================================================
# 8. EXPORT DES RESULTATS
# ============================================================

print("\n[7/7] Export des résultats...")

output = {
    "model_name": "cancer-type-classifier",
    "model_version": str(version.version),
    "model_run_id": version.run_id,
    "method": "permutation_importance_log_loss",
    "selected_features": selected_features,
    "default_values": defaults,
    "ranking": ranking.to_dict(orient="records"),
    "metrics": {
        "f1_full": float(f1_full),
        "f1_reduced": float(f1_reduced),
        "log_loss_full": float(loss_full),
        "log_loss_reduced": float(loss_reduced),
        "prediction_agreement": agreement,
        "threshold": float(threshold)
    }
}

# Ne pas exporter une configuration non validée.
if f1_reduced < threshold or reference_f1 is None:

    output_path = ROOT / "config/form_features_candidate.json"

    print(
        "Sélection candidate : "
        "validation supplémentaire nécessaire."
    )

else:

    output_path = ROOT / "config/form_features.json"

with open(output_path, "w", encoding="utf-8") as f:

    json.dump(
        output,
        f,
        indent=2,
        ensure_ascii=False
    )

print(f"\nFichier généré : {output_path}")
print("Analyse terminée.")
