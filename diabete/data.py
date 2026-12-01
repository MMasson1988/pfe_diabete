"""Phase 1 — Chargement des données, contrôle du schéma et dictionnaire des données.

Place dans le pipeline : premier module appelé par main.py.
- Reçoit : le chemin du CSV BRFSS 2015 non équilibré (253 680 lignes, cible + 21 variables).
- Produit : un DataFrame propre (colonnes vérifiées, codes entiers), le dictionnaire des
  données (phase 1) et le découpage entraînement / test utilisé par toutes les phases
  suivantes (3 à 6).
- Utilisé par : main.py (load_data, data_dictionary, split).
- S'appuie sur : config.py (chemins, liste des variables, graine, taille du test).
"""
# Rend possibles les annotations modernes `Path | str` et `int | None` dans les
# signatures, même sur des versions de Python antérieures à 3.10.
from __future__ import annotations

import urllib.request
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

# Import relatif (le point désigne le package courant `diabete`) : on importe
# diabete/config.py sous l'alias court C.
from . import config as C


def download_data(dest: Path = C.RAW_FILE) -> Path:
    """Télécharge le fichier binaire NON équilibré s'il est absent.

    Source officielle : Kaggle (alexteboul/diabetes-health-indicators-dataset).
    Le téléchargement Kaggle exige un compte ; on passe donc par un miroir public
    identique. On peut aussi déposer manuellement le CSV dans le dossier data/.

    Paramètre : dest, chemin où enregistrer le CSV (par défaut data/...BRFSS2015.csv).
    Renvoie : ce même chemin une fois le fichier disponible.
    Lève FileNotFoundError si aucune URL de C.DATA_URLS n'a fonctionné.
    """
    # Rien à faire si le fichier est déjà là : pas de téléchargement inutile.
    if dest.exists():
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    # On essaie chaque miroir dans l'ordre ; le premier qui répond suffit (return).
    for url in C.DATA_URLS:
        try:
            print(f"Téléchargement : {url}")
            urllib.request.urlretrieve(url, dest)
            return dest
        # Toute erreur (réseau, URL morte...) est affichée puis on passe au miroir suivant.
        # « pragma: no cover » indique aux outils de couverture de tests d'ignorer ce bloc.
        except Exception as exc:  # pragma: no cover - dépend du réseau
            print(f"  échec ({exc}), essai suivant…")
    # Si la boucle se termine sans `return`, tous les miroirs ont échoué : on arrête
    # avec un message qui explique comment obtenir le fichier à la main.
    raise FileNotFoundError(
        f"Impossible de télécharger les données. Déposez {dest.name} dans {dest.parent} "
        "(Kaggle : alexteboul/diabetes-health-indicators-dataset)."
    )


def load_data(path: Path | str = C.RAW_FILE, sample: int | None = None) -> pd.DataFrame:
    """Charge le CSV, vérifie le schéma et convertit les codes en entiers.

    Paramètres :
        path   : chemin du CSV (Path ou chaîne) ; téléchargé s'il n'existe pas.
        sample : si un entier est donné, ne garde qu'un sous-échantillon stratifié de
                 cette taille (test rapide du code uniquement).
    Renvoie : un DataFrame avec exactement les colonnes [cible] + C.FEATURES, en int16.
    Lève ValueError si le fichier 50/50 est fourni ou si des colonnes manquent.
    """
    # Accepte une chaîne (venant de la ligne de commande) et la convertit en Path.
    path = Path(path)
    # Garde-fou méthodologique : le fichier « 5050split » a été rééquilibré
    # artificiellement. Les scores calculés dessus (précision notamment) seraient
    # trompeurs, car la vraie population ne compte que 13,9 % de positifs.
    if path.name == C.FORBIDDEN_FILE:
        raise ValueError("Le fichier 5050split est équilibré artificiellement : "
                         "il ne doit pas servir à évaluer le modèle.")
    if not path.exists():
        download_data(path)
    # pd.read_csv lit le fichier et renvoie un DataFrame (tableau à colonnes nommées).
    df = pd.read_csv(path)

    # Contrôle du schéma : on vérifie par différence d'ensembles que toutes les colonnes
    # attendues sont présentes, pour échouer tôt avec un message clair plutôt que par
    # une erreur obscure plus loin dans le pipeline.
    expected = [C.TARGET] + C.FEATURES
    missing = set(expected) - set(df.columns)
    if missing:
        raise ValueError(f"Colonnes manquantes : {sorted(missing)}")
    # df[liste] sélectionne ces colonnes dans cet ordre (et écarte d'éventuelles autres).
    # Le CSV stocke les codes sous forme de réels (1.0, 0.0...) ; astype("int16") les
    # convertit en entiers sur 2 octets : valeurs exactes et mémoire divisée par 4 par
    # rapport au float64 (les valeurs observées, IMC compris, restent sous 100).
    df = df[expected].astype("int16")  # toutes les valeurs sont des codes entiers

    if sample:  # mode rapide pour tester le code, jamais pour les résultats du mémoire
        # On détourne train_test_split pour tirer un sous-échantillon : train_size=entier
        # donne le nombre de lignes gardées ; la seconde partie est ignorée (`_`).
        # stratify conserve la proportion de 13,9 % de positifs dans l'échantillon ;
        # random_state=C.SEED rend le tirage reproductible.
        df, _ = train_test_split(df, train_size=sample, stratify=df[C.TARGET],
                                 random_state=C.SEED)
        # Après le tirage, l'index garde les numéros de ligne d'origine (désordonnés) ;
        # reset_index(drop=True) le renumérote de 0 à n-1 sans garder l'ancien en colonne.
        df = df.reset_index(drop=True)
    return df


def data_dictionary(df: pd.DataFrame | None = None) -> pd.DataFrame:
    """Dictionnaire des données : signification, type, codage, question, plage observée.

    Paramètre : df (facultatif), le DataFrame chargé. S'il est fourni, on ajoute pour
    chaque variable le minimum, le maximum et le nombre de modalités observés.
    Renvoie : un DataFrame avec une ligne par variable (cible comprise).
    """
    # Construction classique en pandas : on accumule une liste de dictionnaires
    # (une ligne chacun), puis on crée le DataFrame en une seule fois à la fin.
    rows = []
    for var, meta in C.DATA_DICTIONARY.items():
        codage = meta["codage"]
        # Pour les variables codées, le codage est un dictionnaire {code: libellé} :
        # on le met à plat en texte « 1 = Excellente ; 2 = Très bonne ; ... » pour le CSV.
        # Pour les variables numériques, c'est déjà une phrase et on la garde telle quelle.
        if isinstance(codage, dict):
            codage = " ; ".join(f"{k} = {v}" for k, v in codage.items())
        row = dict(variable=var, signification=meta["libelle"], type=meta["type"],
                   codage=codage, question=meta["question"], simplicite=meta["simplicite"])
        # Plage observée : permet de vérifier que les codes réels correspondent bien au
        # codage documenté (ex. Age entre 1 et 13). int(...) convertit le type numpy en
        # entier Python standard.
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

    Paramètre : df, le DataFrame renvoyé par load_data.
    Renvoie : le quadruplet (X_train, X_test, y_train, y_test), dans cet ordre
    (ordre imposé par train_test_split) ; 80 % / 20 % des lignes.
    """
    # Convention scikit-learn : X = tableau des variables explicatives (DataFrame),
    # y = vecteur de la cible (Series).
    X = df[C.FEATURES]
    y = df[C.TARGET]
    # stratify=y : la proportion de positifs (13,9 %) est identique dans les deux parts.
    # Sans cela, avec des classes déséquilibrées, le hasard pourrait donner un test un
    # peu plus ou un peu moins riche en diabétiques et fausser l'évaluation.
    # random_state=C.SEED : même découpage à chaque exécution, donc résultats
    # reproductibles et phases relançables séparément sur les mêmes individus.
    # Aucun rééquilibrage ici : le test doit garder la distribution réelle.
    return train_test_split(X, y, test_size=C.TEST_SIZE, stratify=y, random_state=C.SEED)
