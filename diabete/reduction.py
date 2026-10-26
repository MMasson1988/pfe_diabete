"""Phase 5 — Réduction du questionnaire : importance des variables (permutation, SHAP),
élimination récursive une à une et courbe « nombre de questions / performance »."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.model_selection import cross_validate, train_test_split

from . import config as C
from .modeling import cv_splitter, make_pipeline
from .plotting import BLUE, ORANGE, INK2, save, style_axes, plt


def _inner_split(X, y):
    """Sous-découpage de l'ENTRAÎNEMENT (le test reste intact) pour mesurer l'importance."""
    return train_test_split(X, y, test_size=0.2, stratify=y, random_state=C.SEED)


def _transform_for_estimator(pipe, X):
    """Applique les transformations du pipeline (pas les échantillonneurs) avant le modèle."""
    Xt = X
    for _, step in pipe.steps[:-1]:
        if hasattr(step, "transform"):
            Xt = step.transform(Xt)
    return Xt


def permutation_ranking(cfg: dict, X, y, features, n_repeats: int = 5, max_val: int = 20000):
    X_fit, X_val, y_fit, y_val = _inner_split(X[features], y)
    if len(X_val) > max_val:
        X_val, _, y_val, _ = train_test_split(X_val, y_val, train_size=max_val, stratify=y_val,
                                              random_state=C.SEED)
    pipe = make_pipeline(cfg["modele"], cfg["strategie"]).fit(X_fit, y_fit)
    pi = permutation_importance(pipe, X_val, y_val, scoring="average_precision",
                                n_repeats=n_repeats, random_state=C.SEED, n_jobs=1)
    return pd.DataFrame(dict(variable=features, importance_permutation=pi.importances_mean,
                             et_permutation=pi.importances_std)
                        ).sort_values("importance_permutation", ascending=False), pipe, X_val


def shap_ranking(pipe, X_val, n: int = 3000):
    """Valeurs SHAP (moyenne des |SHAP|) ; renvoie aussi la figure « beeswarm »."""
    import shap

    Xs = X_val.sample(min(n, len(X_val)), random_state=C.SEED)
    est = pipe.steps[-1][1]
    Xt = _transform_for_estimator(pipe, Xs)
    if est.__class__.__name__ == "LogisticRegression":
        explainer = shap.LinearExplainer(est, Xt)
        sv = explainer.shap_values(Xt)
    else:
        explainer = shap.TreeExplainer(est)
        sv = explainer.shap_values(Xt)
        if isinstance(sv, list):
            sv = sv[1]
        elif sv.ndim == 3:
            sv = sv[:, :, 1]
    imp = pd.DataFrame(dict(variable=list(Xs.columns), shap_moy_abs=np.abs(sv).mean(axis=0)))
    shap.summary_plot(sv, pd.DataFrame(np.asarray(Xt), columns=Xs.columns), show=False,
                      plot_size=(9, 7), max_display=len(Xs.columns))
    fig = plt.gcf()
    fig.suptitle("Valeurs SHAP — contribution de chaque variable au score de risque",
                 x=0.01, y=1.02, ha="left", fontsize=11)
    path = save(fig, "07_shap_beeswarm")
    return imp.sort_values("shap_moy_abs", ascending=False), path


def combined_importance(perm: pd.DataFrame, shp: pd.DataFrame) -> pd.DataFrame:
    df = perm.merge(shp, on="variable")
    df["rang_permutation"] = df["importance_permutation"].rank(ascending=False)
    df["rang_shap"] = df["shap_moy_abs"].rank(ascending=False)
    df["rang_moyen"] = (df["rang_permutation"] + df["rang_shap"]) / 2
    df["simplicite"] = df["variable"].map(lambda v: C.DATA_DICTIONARY[v]["simplicite"])
    return df.sort_values("rang_moyen").reset_index(drop=True)


def backward_elimination(cfg: dict, X, y, k: int = 3, verbose: bool = True) -> pd.DataFrame:
    """Retrait des variables une à une.

    À chaque étape : (1) score de l'ensemble courant en validation croisée (AUC PR, AUC ROC) ;
    (2) recalcul de l'importance par permutation sur l'ensemble courant ; (3) retrait de la
    variable la moins utile. Les variables listées dans EXCLUDE_FROM_QUESTIONNAIRE sont
    retirées d'emblée.
    """
    current = [f for f in C.FEATURES if f not in C.EXCLUDE_FROM_QUESTIONNAIRE]
    rows = []
    while current:
        pipe = make_pipeline(cfg["modele"], cfg["strategie"])
        res = cross_validate(pipe, X[current], y, cv=cv_splitter(k),
                             scoring={"ap": "average_precision", "roc": "roc_auc"})
        ap, roc = res["test_ap"], res["test_roc"]
        if len(current) > 1:
            perm, _, _ = permutation_ranking(cfg, X, y, current, n_repeats=3, max_val=10000)
            weakest = perm.iloc[-1]["variable"]
        else:
            weakest = current[0]
        rows.append(dict(n_questions=len(current), auc_pr=ap.mean(), auc_pr_et=ap.std(),
                         auc_roc=roc.mean(), auc_roc_et=roc.std(),
                         variables=", ".join(current), retiree_ensuite=weakest))
        if verbose:
            print(f"  {len(current):>2} questions | AUC PR {ap.mean():.4f} | AUC ROC {roc.mean():.4f}"
                  f" | prochaine retirée : {weakest}")
        current = [f for f in current if f != weakest]
    return pd.DataFrame(rows)


def choose_k(curve: pd.DataFrame, target: int = C.N_QUESTIONS_TARGET,
             tol: float = C.PR_AUC_TOLERANCE, k_min: int = 8, k_max: int = 12) -> dict:
    """Plus petit nombre de questions dont l'AUC PR reste à `tol` du maximum,
    borné à « une dizaine » de questions [k_min, k_max]."""
    best = curve["auc_pr"].max()
    ok = curve[curve["auc_pr"] >= best - tol]
    k_tol = int(ok["n_questions"].min())
    k = int(np.clip(k_tol, k_min, k_max))
    row = curve[curve["n_questions"] == k].iloc[0]
    return dict(n_questions=k, k_tolerance=k_tol, auc_pr_max=float(best),
                auc_pr_choisi=float(row["auc_pr"]), auc_roc_choisi=float(row["auc_roc"]),
                perte_auc_pr=float(best - row["auc_pr"]),
                variables=row["variables"].split(", "))


def fig_curve(curve: pd.DataFrame, choice: dict, prevalence: float):
    fig, ax = plt.subplots(figsize=(9, 4.3))
    c = curve.sort_values("n_questions")
    ax.plot(c.n_questions, c.auc_roc, color=ORANGE, lw=2, marker="o", ms=4, label="AUC ROC")
    ax.fill_between(c.n_questions, c.auc_roc - c.auc_roc_et, c.auc_roc + c.auc_roc_et,
                    color=ORANGE, alpha=0.15, lw=0)
    ax.plot(c.n_questions, c.auc_pr, color=BLUE, lw=2, marker="o", ms=4, label="AUC PR")
    ax.fill_between(c.n_questions, c.auc_pr - c.auc_pr_et, c.auc_pr + c.auc_pr_et,
                    color=BLUE, alpha=0.15, lw=0)
    ax.axhline(prevalence, color=INK2, ls=":", lw=1)
    ax.text(c.n_questions.max(), prevalence + 0.01, f"AUC PR d'un tirage au hasard = {prevalence:.2f}",
            ha="right", fontsize=7.5, color=INK2)
    k = choice["n_questions"]
    ax.axvline(k, color=INK2, ls="--", lw=1)
    ax.annotate(f"{k} questions retenues\nAUC PR {choice['auc_pr_choisi']:.3f} "
                f"(−{choice['perte_auc_pr']:.3f})",
                xy=(k, choice["auc_pr_choisi"]), xytext=(k + 1.2, choice["auc_pr_choisi"] + 0.15),
                fontsize=8, arrowprops=dict(arrowstyle="->", color=INK2))
    ax.set_xlabel("Nombre de questions (variables conservées)")
    ax.set_ylabel("Score (validation croisée)")
    ax.set_xticks(c.n_questions)
    ax.set_ylim(0, 1)
    ax.legend(loc="lower right")
    ax.set_title("Courbe « nombre de questions / performance »", loc="left")
    style_axes(ax, grid="y")
    return save(fig, "08_courbe_questions_performance")


def fig_importance(imp: pd.DataFrame):
    d = imp.sort_values("rang_moyen", ascending=False)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.5), sharey=True)
    axes[0].barh(d.variable, d.importance_permutation, xerr=d.et_permutation, color=BLUE,
                 height=0.65, error_kw=dict(lw=0.8))
    axes[0].set_title("Importance par permutation (baisse d'AUC PR)", loc="left")
    axes[1].barh(d.variable, d.shap_moy_abs, color=BLUE, height=0.65)
    axes[1].set_title("Moyenne des |valeurs SHAP|", loc="left")
    for ax in axes:
        style_axes(ax, grid="x")
        ax.tick_params(axis="y", labelsize=8)
    fig.tight_layout()
    return save(fig, "09_importance_variables")
