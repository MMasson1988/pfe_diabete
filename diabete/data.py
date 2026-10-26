"""Phase 1 — Chargement des données, contrôle du schéma et dictionnaire des données."""
from __future__ import annotations

import urllib.request
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from . import config as C


def download_data(dest: Path = C.RAW_FILE) -> Path:
    """Télécharge le fichier binaire NON équilibré s'il est absent.

    Source officielle : Kaggle (alexteboul/diabetes-health-indicators-dataset).
    Le téléchargement Kaggle exige un compte ; on passe donc par un miroir public
    identique. On peut aussi déposer manuellement le CSV dans le dossier data/.
    """
    if dest.exists():
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    for url in C.DATA_URLS:
        try:
            print(f"Téléchargement : {url}")
            urllib.request.urlretrieve(url, dest)
            return dest
        except Exception as exc:  # pragma: no cover - dépend du réseau
            print(f"  échec ({exc}), essai suivant…")
    raise FileNotFoundError(
        f"Impossible de télécharger les données. Déposez {dest.name} dans {dest.parent} "
        "(Kaggle : alexteboul/diabetes-health-indicators-dataset)."
    )


def load_data(path: Path | str = C.RAW_FILE, sample: int | None = None) -> pd.DataFrame:
    """Charge le CSV, vérifie le schéma et convertit les codes en entiers."""
    path = Path(path)
    if path.name == C.FORBIDDEN_FILE:
        raise ValueError("Le fichier 5050split est équilibré artificiellement : "
                         "il ne doit pas servir à évaluer le modèle.")
    if not path.exists():
        download_data(path)
    df = pd.read_csv(path)

    expected = [C.TARGET] + C.FEATURES
    missing = set(expected) - set(df.columns)
    if missing:
        raise ValueError(f"Colonnes manquantes : {sorted(missing)}")
    df = df[expected].astype("int16")  # toutes les valeurs sont des codes entiers

    if sample:  # mode rapide pour tester le code, jamais pour les résultats du mémoire
        df, _ = train_test_split(df, train_size=sample, stratify=df[C.TARGET],
                                 random_state=C.SEED)
        df = df.reset_index(drop=True)
    return df


def data_dictionary(df: pd.DataFrame | None = None) -> pd.DataFrame:
    """Dictionnaire des données : signification, type, codage, question, plage observée."""
    rows = []
    for var, meta in C.DATA_DICTIONARY.items():
        codage = meta["codage"]
        if isinstance(codage, dict):
            codage = " ; ".join(f"{k} = {v}" for k, v in codage.items())
        row = dict(variable=var, signification=meta["libelle"], type=meta["type"],
                   codage=codage, question=meta["question"], simplicite=meta["simplicite"])
        if df is not None:
            row["min"] = int(df[var].min())
            row["max"] = int(df[var].max())
            row["n_modalites"] = int(df[var].nunique())
        rows.append(row)
    return pd.DataFrame(rows)


def split(df: pd.DataFrame):
    """Séparation entraînement / test stratifiée (Phase 3).

    Le jeu de test est mis de côté immédiatement et n'est utilisé qu'une seule fois,
    en phase 6. Toutes les décisions (rééquilibrage, modèle, variables, seuil) sont
    prises sur l'entraînement par validation croisée.
    """
    X = df[C.FEATURES]
    y = df[C.TARGET]
    return train_test_split(X, y, test_size=C.TEST_SIZE, stratify=y, random_state=C.SEED)
