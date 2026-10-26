"""Phases 3 et 4 — Rééquilibrage dans un Pipeline imbalanced-learn et comparaison
des modèles en validation croisée stratifiée.

Principe anti-fuite : le rééquilibrage (sous-échantillonnage, SMOTE) est une étape du
Pipeline imblearn. Il n'est donc appliqué qu'aux plis d'entraînement de chaque
itération de validation croisée ; les plis de validation gardent la distribution réelle
(≈ 14 % de diabétiques). Le jeu de test n'intervient jamais ici.
"""
from __future__ import annotations

import time

import pandas as pd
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

MODELS = {
    "regression_logistique": "Régression logistique",
    "foret_aleatoire": "Forêt aléatoire",
    "lightgbm": "LightGBM",
}
STRATEGIES = {
    "aucune": "Aucun rééquilibrage (référence)",
    "ponderation": "Pondération des classes",
    "sous_echantillonnage": "Sous-échantillonnage aléatoire",
    "smote": "SMOTE (sur-échantillonnage synthétique)",
}
SCORING = {
    "rappel": "recall", "precision": "precision", "f1": "f1",
    "auc_roc": "roc_auc", "auc_pr": "average_precision",
}


def make_estimator(model: str, weighted: bool, n_jobs: int = -1):
    cw = "balanced" if weighted else None
    if model == "regression_logistique":
        return LogisticRegression(max_iter=2000, class_weight=cw)
    if model == "foret_aleatoire":
        return RandomForestClassifier(
            n_estimators=200, min_samples_leaf=20, max_features="sqrt", max_samples=0.5,
            class_weight="balanced_subsample" if weighted else None,
            n_jobs=n_jobs, random_state=C.SEED)
    if model == "lightgbm":
        return LGBMClassifier(
            n_estimators=400, learning_rate=0.05, num_leaves=31, min_child_samples=50,
            subsample=0.8, subsample_freq=1, colsample_bytree=0.8, class_weight=cw,
            random_state=C.SEED, n_jobs=n_jobs, verbose=-1)
    raise ValueError(model)


def make_pipeline(model: str, strategy: str, n_jobs: int = -1) -> Pipeline:
    """Construit le Pipeline : [rééquilibrage] -> [standardisation] -> modèle."""
    steps = []
    if strategy == "sous_echantillonnage":
        steps.append(("reequilibrage", RandomUnderSampler(random_state=C.SEED)))
    elif strategy == "smote":
        steps.append(("reequilibrage", SMOTE(random_state=C.SEED)))
    if model == "regression_logistique":
        steps.append(("standardisation", StandardScaler()))
    steps.append(("modele", make_estimator(model, weighted=(strategy == "ponderation"), n_jobs=n_jobs)))
    return Pipeline(steps)


def cv_splitter(k: int = C.CV_FOLDS) -> StratifiedKFold:
    return StratifiedKFold(n_splits=k, shuffle=True, random_state=C.SEED)


def evaluate(pipe, X, y, k: int = C.CV_FOLDS) -> dict:
    t0 = time.time()
    res = cross_validate(pipe, X, y, cv=cv_splitter(k), scoring=SCORING, n_jobs=1)
    out = {}
    for m in SCORING:
        out[f"{m}_moy"] = res[f"test_{m}"].mean()
        out[f"{m}_et"] = res[f"test_{m}"].std()
    out["duree_s"] = time.time() - t0
    return out


def compare_models(X_train, y_train, k: int = C.CV_FOLDS, models=None, strategies=None,
                   verbose: bool = True) -> pd.DataFrame:
    """Évalue toutes les combinaisons modèle x stratégie de rééquilibrage."""
    rows = []
    for model in models or MODELS:
        for strat in strategies or STRATEGIES:
            r = evaluate(make_pipeline(model, strat), X_train, y_train, k)
            r.update(modele=model, strategie=strat)
            rows.append(r)
            if verbose:
                print(f"  {MODELS[model]:<22} | {strat:<20} | AUC PR {r['auc_pr_moy']:.4f} "
                      f"| rappel {r['rappel_moy']:.3f} | précision {r['precision_moy']:.3f} "
                      f"| {r['duree_s']:.0f} s")
    df = pd.DataFrame(rows)
    cols = ["modele", "strategie"] + [c for c in df.columns if c not in ("modele", "strategie")]
    return df[cols].sort_values("auc_pr_moy", ascending=False).reset_index(drop=True)


def best_config(results: pd.DataFrame) -> dict:
    """Retient la meilleure AUC PR moyenne ; à 0,002 près, on préfère le modèle le plus simple."""
    order = {"regression_logistique": 0, "lightgbm": 1, "foret_aleatoire": 2}
    best = results["auc_pr_moy"].max()
    near = results[results["auc_pr_moy"] >= best - 0.002].copy()
    near["complexite"] = near["modele"].map(order)
    row = near.sort_values(["complexite", "auc_pr_moy"], ascending=[True, False]).iloc[0]
    return dict(modele=row["modele"], strategie=row["strategie"],
                auc_pr=float(row["auc_pr_moy"]), auc_roc=float(row["auc_roc_moy"]))


def fig_comparison(results: pd.DataFrame):
    metrics = [("auc_pr", "AUC PR"), ("auc_roc", "AUC ROC"), ("rappel", "Rappel (seuil 0,5)"),
               ("precision", "Précision (seuil 0,5)")]
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.8), sharey=True)
    strats = list(STRATEGIES)
    models = list(MODELS)
    w = 0.8 / len(strats)
    for ax, (m, title) in zip(axes, metrics):
        for i, s in enumerate(strats):
            vals = [results.query("modele == @mo and strategie == @s")[f"{m}_moy"].squeeze()
                    for mo in models]
            errs = [results.query("modele == @mo and strategie == @s")[f"{m}_et"].squeeze()
                    for mo in models]
            ax.barh([j + i * w for j in range(len(models))], vals, height=w * 0.9, xerr=errs,
                    color=SERIES[i], label=s.replace("_", " "), error_kw=dict(lw=0.8))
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
