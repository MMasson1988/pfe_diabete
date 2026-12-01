"""Phases 3 et 4 — Rééquilibrage dans un Pipeline imbalanced-learn et comparaison
des modèles en validation croisée stratifiée.

Principe anti-fuite : le rééquilibrage (sous-échantillonnage, SMOTE) est une étape du
Pipeline imblearn. Il n'est donc appliqué qu'aux plis d'entraînement de chaque
itération de validation croisée ; les plis de validation gardent la distribution réelle
(≈ 14 % de diabétiques). Le jeu de test n'intervient jamais ici.

Rôle dans le projet
-------------------
- Reçoit : X_train, y_train (80 % des données, découpage stratifié fait dans data.split).
- Produit : un tableau 3 modèles x 4 stratégies (moyennes et écarts-types des métriques
  sur les plis), la figure 06_comparaison_modeles.png et la meilleure configuration
  {modele, strategie, auc_pr, auc_roc}.
- Appelé par : main.py (phase34), qui écrit outputs/tables/comparaison_modeles.csv et
  outputs/meilleure_config.json.
- Réutilisé par : reduction.py et evaluation.py (make_pipeline, cv_splitter, MODELS,
  STRATEGIES), pour que toutes les phases construisent exactement le même modèle.

Pourquoi l'AUC PR (average precision) comme critère principal ?
---------------------------------------------------------------
Avec 13,9 % de positifs, un modèle qui répond toujours « pas de diabète » obtient
86 % d'exactitude sans rien détecter : l'exactitude est trompeuse. L'AUC PR résume la
courbe précision / rappel sur tous les seuils et se concentre sur la classe positive.
Sa valeur « au hasard » vaut la prévalence (≈ 0,14), pas 0,5 comme l'AUC ROC.
"""
from __future__ import annotations

import time

import pandas as pd
# imblearn.pipeline.Pipeline (et non sklearn.pipeline.Pipeline) : c'est lui qui accepte
# des échantillonneurs (fit_resample) comme étapes et ne les exécute qu'à l'entraînement.
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from imblearn.under_sampling import RandomUnderSampler
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.preprocessing import StandardScaler

from . import config as C
from .plotting import SERIES, save, style_axes, plt

# Identifiants internes (clés) -> libellés affichés dans les figures et le rapport.
MODELS = {
    "regression_logistique": "Régression logistique",
    "foret_aleatoire": "Forêt aléatoire",
    "lightgbm": "LightGBM",
}
# Les 4 façons de traiter le déséquilibre des classes :
# - aucune : référence, pour mesurer ce que les autres stratégies apportent ;
# - ponderation : on garde toutes les lignes, mais une erreur sur un diabétique coûte plus
#   cher dans la fonction de perte (paramètre class_weight du modèle) ;
# - sous_echantillonnage : on retire au hasard des non-diabétiques jusqu'à avoir 50/50
#   (rapide, mais on jette beaucoup d'information) ;
# - smote : on crée des diabétiques « synthétiques » par interpolation entre un positif
#   et l'un de ses plus proches voisins positifs.
STRATEGIES = {
    "aucune": "Aucun rééquilibrage (référence)",
    "ponderation": "Pondération des classes",
    "sous_echantillonnage": "Sous-échantillonnage aléatoire",
    "smote": "SMOTE (sur-échantillonnage synthétique)",
}
# Nom court (français) -> nom du « scorer » scikit-learn utilisé par cross_validate.
# rappel, precision et f1 dépendent du seuil (0,5 par défaut de predict) ;
# auc_roc et auc_pr ("average_precision") utilisent les probabilités, sans seuil.
SCORING = {
    "rappel": "recall", "precision": "precision", "f1": "f1",
    "auc_roc": "roc_auc", "auc_pr": "average_precision",
}


def make_estimator(model: str, weighted: bool, n_jobs: int = -1):
    """Crée le classifieur brut (sans rééquilibrage ni prétraitement).

    Paramètres
    ----------
    model : clé de MODELS ("regression_logistique", "foret_aleatoire" ou "lightgbm").
    weighted : True pour la stratégie « ponderation » (active class_weight).
    n_jobs : nombre de cœurs pour la forêt et LightGBM (-1 = tous).

    Renvoie
    -------
    Un estimateur scikit-learn non entraîné. Lève ValueError si `model` est inconnu.
    """
    # class_weight="balanced" : chaque classe reçoit un poids inversement proportionnel à
    # sa fréquence (ici ≈ 3,6 pour les diabétiques et ≈ 0,58 pour les autres). Le modèle
    # « voit » donc autant de masse de chaque classe, sans dupliquer ni supprimer de ligne.
    cw = "balanced" if weighted else None
    if model == "regression_logistique":
        # max_iter=2000 : laisse au solveur assez d'itérations pour converger
        # (la régularisation L2 par défaut, C=1, est conservée).
        return LogisticRegression(max_iter=2000, class_weight=cw)
    if model == "foret_aleatoire":
        # n_estimators=200 : nombre d'arbres moyennés.
        # min_samples_leaf=20 : une feuille contient au moins 20 personnes ; empêche les
        #   arbres d'apprendre des cas isolés (surapprentissage) et lisse les probabilités.
        # max_features="sqrt" : à chaque nœud, seules √21 ≈ 4 variables tirées au hasard
        #   sont candidates ; cela décorrèle les arbres.
        # max_samples=0.5 : chaque arbre est appris sur un tirage bootstrap de 50 % des
        #   lignes (plus rapide sur 200 000 lignes, et arbres plus variés).
        # "balanced_subsample" : comme "balanced", mais les poids sont recalculés dans
        #   l'échantillon bootstrap de chaque arbre.
        return RandomForestClassifier(
            n_estimators=200, min_samples_leaf=20, max_features="sqrt", max_samples=0.5,
            class_weight="balanced_subsample" if weighted else None,
            n_jobs=n_jobs, random_state=C.SEED)
    if model == "lightgbm":
        # Gradient boosting : les arbres sont construits l'un après l'autre, chacun
        # corrigeant les erreurs des précédents.
        # n_estimators=400 et learning_rate=0.05 : beaucoup de petits pas plutôt que
        #   quelques grands ; plus stable, moins de surapprentissage.
        # num_leaves=31 : nombre maximal de feuilles par arbre (complexité d'un arbre ;
        #   LightGBM fait pousser les arbres feuille par feuille, pas niveau par niveau).
        # min_child_samples=50 : au moins 50 lignes par feuille (même rôle que
        #   min_samples_leaf de la forêt).
        # subsample=0.8 + subsample_freq=1 : chaque arbre n'utilise que 80 % des lignes,
        #   retirées à chaque itération (sans subsample_freq ≥ 1, subsample serait ignoré).
        # colsample_bytree=0.8 : chaque arbre n'utilise que 80 % des variables.
        # verbose=-1 : supprime les messages d'information de LightGBM.
        return LGBMClassifier(
            n_estimators=400, learning_rate=0.05, num_leaves=31, min_child_samples=50,
            subsample=0.8, subsample_freq=1, colsample_bytree=0.8, class_weight=cw,
            random_state=C.SEED, n_jobs=n_jobs, verbose=-1)
    raise ValueError(model)


def make_pipeline(model: str, strategy: str, n_jobs: int = -1) -> Pipeline:
    """Construit le Pipeline : [rééquilibrage] -> [standardisation] -> modèle.

    Paramètres
    ----------
    model : clé de MODELS.
    strategy : clé de STRATEGIES.
    n_jobs : transmis à make_estimator.

    Renvoie
    -------
    Un Pipeline imbalanced-learn non entraîné. C'est l'unique « recette » du modèle,
    réutilisée telle quelle par les phases 5 (réduction) et 6 (évaluation finale).

    Pourquoi le rééquilibrage est DANS le pipeline : si l'on appliquait SMOTE ou le
    sous-échantillonnage à tout X_train AVANT la validation croisée, les plis de
    validation contiendraient des individus synthétiques fabriqués à partir de lignes
    d'entraînement (fuite de données) et n'auraient plus la prévalence réelle de 14 %.
    Les scores seraient alors trop optimistes. Dans le Pipeline imblearn, l'étape
    « reequilibrage » n'est exécutée que pendant fit() ; predict / predict_proba la
    sautent et travaillent sur les données telles qu'elles sont.
    """
    steps = []
    # Pour « aucune » et « ponderation », pas d'étape d'échantillonnage : la pondération
    # se règle dans le modèle lui-même (class_weight), voir make_estimator.
    if strategy == "sous_echantillonnage":
        steps.append(("reequilibrage", RandomUnderSampler(random_state=C.SEED)))
    elif strategy == "smote":
        steps.append(("reequilibrage", SMOTE(random_state=C.SEED)))
    # Standardisation (moyenne 0, écart-type 1) uniquement pour la régression logistique :
    # sa régularisation et son solveur sont sensibles à l'échelle des variables (IMC de 12
    # à 98 contre 0/1 pour les binaires). Les arbres, eux, ne comparent que des seuils et
    # sont insensibles à l'échelle. Placé dans le pipeline, le StandardScaler apprend
    # moyenne et écart-type sur le seul pli d'entraînement (pas de fuite).
    if model == "regression_logistique":
        steps.append(("standardisation", StandardScaler()))
    steps.append(("modele", make_estimator(model, weighted=(strategy == "ponderation"), n_jobs=n_jobs)))
    return Pipeline(steps)


def cv_splitter(k: int = C.CV_FOLDS) -> StratifiedKFold:
    """Découpeur de validation croisée stratifiée en `k` plis.

    « Stratifiée » : chaque pli garde la même proportion de diabétiques (≈ 14 %) que
    l'ensemble. Sans cela, avec une classe minoritaire, un pli pourrait par hasard en
    contenir nettement plus ou moins, ce qui rendrait les scores instables et non
    comparables d'un pli à l'autre. shuffle=True mélange les lignes avant découpage ;
    random_state fixe ce mélange pour que toutes les phases utilisent les mêmes plis.

    Renvoie un objet StratifiedKFold à passer au paramètre `cv` de scikit-learn.
    """
    return StratifiedKFold(n_splits=k, shuffle=True, random_state=C.SEED)


def evaluate(pipe, X, y, k: int = C.CV_FOLDS) -> dict:
    """Évalue un pipeline en validation croisée stratifiée à `k` plis.

    Pour chaque pli : entraînement (rééquilibrage compris) sur k-1 plis, puis calcul des
    métriques de SCORING sur le pli restant, laissé dans sa distribution réelle.

    Renvoie un dictionnaire {<métrique>_moy, <métrique>_et, duree_s} : moyenne et
    écart-type sur les k plis (l'écart-type mesure la stabilité du modèle) et durée totale
    en secondes.
    """
    t0 = time.time()
    # n_jobs=1 ici : les plis sont traités l'un après l'autre, car la forêt et LightGBM
    # utilisent déjà tous les cœurs (n_jobs=-1). Paralléliser aux deux niveaux
    # surchargerait la machine.
    res = cross_validate(pipe, X, y, cv=cv_splitter(k), scoring=SCORING, n_jobs=1)
    out = {}
    # cross_validate renvoie un tableau de k scores par métrique, sous la clé "test_<nom>"
    # (« test » désigne ici le pli de validation, pas le jeu de test final).
    for m in SCORING:
        out[f"{m}_moy"] = res[f"test_{m}"].mean()
        out[f"{m}_et"] = res[f"test_{m}"].std()
    out["duree_s"] = time.time() - t0
    return out


def compare_models(X_train, y_train, k: int = C.CV_FOLDS, models=None, strategies=None,
                   verbose: bool = True) -> pd.DataFrame:
    """Évalue toutes les combinaisons modèle x stratégie de rééquilibrage.

    Paramètres
    ----------
    X_train, y_train : jeu d'entraînement uniquement (le test n'est jamais utilisé ici).
    k : nombre de plis de validation croisée.
    models, strategies : sous-listes de clés pour restreindre la grille (par défaut, les
        3 modèles et les 4 stratégies, soit 12 combinaisons).
    verbose : affiche une ligne de résultats par combinaison.

    Renvoie
    -------
    Un DataFrame d'une ligne par combinaison (colonnes modele, strategie, puis les
    moyennes / écarts-types des métriques et la durée), trié par AUC PR décroissante.
    """
    rows = []
    for model in models or MODELS:
        for strat in strategies or STRATEGIES:
            # Un pipeline neuf à chaque combinaison : aucune information ne passe d'un essai
            # à l'autre.
            r = evaluate(make_pipeline(model, strat), X_train, y_train, k)
            r.update(modele=model, strategie=strat)
            rows.append(r)
            if verbose:
                print(f"  {MODELS[model]:<22} | {strat:<20} | AUC PR {r['auc_pr_moy']:.4f} "
                      f"| rappel {r['rappel_moy']:.3f} | précision {r['precision_moy']:.3f} "
                      f"| {r['duree_s']:.0f} s")
    df = pd.DataFrame(rows)
    # Place les colonnes d'identification en premier, puis trie du meilleur au moins bon.
    cols = ["modele", "strategie"] + [c for c in df.columns if c not in ("modele", "strategie")]
    return df[cols].sort_values("auc_pr_moy", ascending=False).reset_index(drop=True)


def best_config(results: pd.DataFrame) -> dict:
    """Retient la meilleure AUC PR moyenne ; à 0,002 près, on préfère le modèle le plus simple.

    Paramètre : results, le DataFrame produit par compare_models.
    Renvoie : {modele, strategie, auc_pr, auc_roc} (moyennes de validation croisée),
    écrit ensuite par main.py dans outputs/meilleure_config.json.
    """
    # Ordre de préférence quand les scores sont quasi égaux : la régression logistique
    # d'abord (interprétable, légère à déployer), puis LightGBM, puis la forêt aléatoire.
    order = {"regression_logistique": 0, "lightgbm": 1, "foret_aleatoire": 2}
    best = results["auc_pr_moy"].max()
    # Tolérance de 0,002 : un écart plus petit n'est pas significatif au regard des
    # écarts-types entre plis ; on ne paie pas la complexité pour un gain illusoire.
    near = results[results["auc_pr_moy"] >= best - 0.002].copy()
    near["complexite"] = near["modele"].map(order)
    # Tri : modèle le plus simple d'abord, puis, à modèle égal, la meilleure AUC PR
    # (c'est ce critère qui départage les stratégies d'un même modèle).
    row = near.sort_values(["complexite", "auc_pr_moy"], ascending=[True, False]).iloc[0]
    return dict(modele=row["modele"], strategie=row["strategie"],
                auc_pr=float(row["auc_pr_moy"]), auc_roc=float(row["auc_roc_moy"]))


def fig_comparison(results: pd.DataFrame):
    """Trace la figure 06_comparaison_modeles.png (4 panneaux de barres horizontales).

    Un panneau par métrique (AUC PR, AUC ROC, rappel et précision au seuil 0,5) ; dans
    chaque panneau, un groupe de barres par modèle et une couleur par stratégie, avec
    l'écart-type entre plis en barre d'erreur.

    Renvoie le chemin du fichier PNG enregistré (via plotting.save).
    """
    metrics = [("auc_pr", "AUC PR"), ("auc_roc", "AUC ROC"), ("rappel", "Rappel (seuil 0,5)"),
               ("precision", "Précision (seuil 0,5)")]
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.8), sharey=True)
    strats = list(STRATEGIES)
    models = list(MODELS)
    # Largeur d'une barre : les 4 stratégies se partagent 80 % de l'espace d'un modèle.
    w = 0.8 / len(strats)
    for ax, (m, title) in zip(axes, metrics):
        for i, s in enumerate(strats):
            # Une valeur par modèle pour la stratégie s ; @mo et @s renvoient aux variables
            # Python dans la requête pandas, .squeeze() transforme la ligne unique en scalaire.
            vals = [results.query("modele == @mo and strategie == @s")[f"{m}_moy"].squeeze()
                    for mo in models]
            errs = [results.query("modele == @mo and strategie == @s")[f"{m}_et"].squeeze()
                    for mo in models]
            # Décalage vertical i * w : les barres des stratégies se placent côte à côte.
            ax.barh([j + i * w for j in range(len(models))], vals, height=w * 0.9, xerr=errs,
                    color=SERIES[i], label=s.replace("_", " "), error_kw=dict(lw=0.8))
        # Étiquette du modèle centrée sur son groupe de barres.
        ax.set_yticks([j + w * (len(strats) - 1) / 2 for j in range(len(models))])
        ax.set_yticklabels([MODELS[mo] for mo in models])
        ax.set_xlim(0, 1)
        ax.set_title(title, loc="left")
        style_axes(ax, grid="x")
    axes[0].legend(title="Rééquilibrage", fontsize=7, title_fontsize=7, loc="lower right")
    fig.suptitle("Comparaison des modèles et des stratégies de rééquilibrage (validation croisée stratifiée)",
                 x=0.01, y=1.02, ha="left", fontsize=11)
    fig.tight_layout()
    return save(fig, "06_comparaison_modeles")
