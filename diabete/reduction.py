"""Phase 5 — Réduction du questionnaire : importance des variables (permutation, SHAP),
élimination récursive une à une et courbe « nombre de questions / performance ».

Rôle dans le projet
-------------------
- Reçoit : la meilleure configuration de la phase 4 (cfg = {"modele", "strategie", ...})
  et le jeu d'ENTRAÎNEMENT (X_train, y_train). Le jeu de test n'est jamais utilisé ici :
  choisir les questions est une décision de modélisation, elle ne doit rien devoir au test.
- Produit :
    * un classement des 21 variables par importance (permutation + SHAP),
      figures 07_shap_beeswarm.png et 09_importance_variables.png ;
    * la courbe « nombre de questions / performance » (élimination une à une),
      figure 08_courbe_questions_performance.png ;
    * le choix final : nombre de questions (entre 8 et 12) et liste des variables.
- Appelé par : main.py (phase5), qui enregistre importance_variables.csv,
  courbe_questions_performance.csv et outputs/selection_questions.json. Cette liste de
  variables est ensuite utilisée par evaluation.py (phase 6) puis par l'application.

Deux mesures d'importance complémentaires
-----------------------------------------
- Permutation : on mélange au hasard une colonne dans un jeu de validation et on mesure
  la BAISSE d'AUC PR. Si le score ne bouge pas, le modèle n'a pas besoin de cette
  variable. Méthode globale, valable pour n'importe quel modèle, exprimée dans l'unité
  de la métrique qui nous intéresse. Limite : deux variables corrélées peuvent
  « se couvrir » l'une l'autre et paraître toutes deux peu importantes.
- SHAP : pour CHAQUE personne, décompose le score du modèle en une somme de
  contributions, une par variable (valeurs de Shapley issues de la théorie des jeux).
  La moyenne des |SHAP| donne une importance globale ; le nuage « beeswarm » montre en
  plus le SENS de l'effet (valeur élevée de la variable -> risque plus ou moins élevé).
  Limite : mesure ce que le modèle UTILISE, pas directement ce qui améliore l'AUC PR.
Le classement combiné fait la moyenne des deux rangs.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.model_selection import cross_validate, train_test_split

from . import config as C
from .modeling import cv_splitter, make_pipeline
from .plotting import BLUE, ORANGE, INK2, save, style_axes, plt


def _inner_split(X, y):
    """Sous-découpage de l'ENTRAÎNEMENT (le test reste intact) pour mesurer l'importance.

    80 % pour ajuster le modèle, 20 % pour mesurer l'importance sur des personnes que le
    modèle n'a pas vues. stratify=y conserve la prévalence de 14 % dans les deux parties.
    Renvoie X_fit, X_val, y_fit, y_val (ordre de train_test_split).
    """
    return train_test_split(X, y, test_size=0.2, stratify=y, random_state=C.SEED)


def _transform_for_estimator(pipe, X):
    """Applique les transformations du pipeline (pas les échantillonneurs) avant le modèle.

    SHAP explique le modèle final (dernière étape du pipeline), qui attend des données
    déjà transformées (par exemple standardisées pour la régression logistique). On
    rejoue donc les étapes intermédiaires qui ont une méthode transform. Les
    échantillonneurs (RandomUnderSampler, SMOTE) n'ont que fit_resample : ils sont
    ignorés, ce qui est voulu, car on n'ajoute ni ne retire de personnes à expliquer.

    Renvoie les données transformées (tableau NumPy si un StandardScaler est appliqué,
    sinon le DataFrame d'origine).
    """
    Xt = X
    for _, step in pipe.steps[:-1]:
        if hasattr(step, "transform"):
            Xt = step.transform(Xt)
    return Xt


def permutation_ranking(cfg: dict, X, y, features, n_repeats: int = 5, max_val: int = 20000):
    """Classe les variables `features` par importance de permutation (baisse d'AUC PR).

    Paramètres
    ----------
    cfg : configuration retenue en phase 4 ({"modele", "strategie", ...}).
    X, y : jeu d'entraînement complet (il est re-découpé en interne 80 / 20).
    features : variables à évaluer (le modèle n'est entraîné que sur elles).
    n_repeats : nombre de mélanges par variable ; on garde la moyenne et l'écart-type.
    max_val : taille maximale du jeu de validation, pour limiter le temps de calcul.

    Renvoie
    -------
    (classement, pipe, X_val) : un DataFrame (variable, importance_permutation,
    et_permutation) trié par importance décroissante, le pipeline entraîné sur la partie
    80 % et le jeu de validation utilisé (réutilisés par shap_ranking).
    """
    X_fit, X_val, y_fit, y_val = _inner_split(X[features], y)
    # Le calcul coûte (nombre de variables x n_repeats) prédictions sur X_val : on
    # sous-échantillonne X_val (de façon stratifiée) s'il dépasse max_val lignes.
    if len(X_val) > max_val:
        X_val, _, y_val, _ = train_test_split(X_val, y_val, train_size=max_val, stratify=y_val,
                                              random_state=C.SEED)
    # Même recette qu'en phase 4 : le rééquilibrage s'applique à X_fit seulement ; X_val
    # garde la distribution réelle.
    pipe = make_pipeline(cfg["modele"], cfg["strategie"]).fit(X_fit, y_fit)
    # scoring="average_precision" : l'importance est mesurée avec le critère de sélection
    # du projet (AUC PR). Une valeur proche de 0 (voire négative) signifie que mélanger
    # la colonne ne dégrade pas le modèle : la variable est inutile pour lui.
    pi = permutation_importance(pipe, X_val, y_val, scoring="average_precision",
                                n_repeats=n_repeats, random_state=C.SEED, n_jobs=1)
    return pd.DataFrame(dict(variable=features, importance_permutation=pi.importances_mean,
                             et_permutation=pi.importances_std)
                        ).sort_values("importance_permutation", ascending=False), pipe, X_val


def shap_ranking(pipe, X_val, n: int = 3000):
    """Valeurs SHAP (moyenne des |SHAP|) ; renvoie aussi la figure « beeswarm ».

    Paramètres
    ----------
    pipe : pipeline déjà entraîné (celui renvoyé par permutation_ranking).
    X_val : personnes à expliquer (jeu de validation interne).
    n : nombre de personnes tirées au hasard pour limiter le temps de calcul.

    Renvoie
    -------
    (classement, chemin) : DataFrame (variable, shap_moy_abs) trié par ordre décroissant
    et chemin de la figure 07_shap_beeswarm.png. Les valeurs SHAP sont exprimées dans
    l'unité de sortie brute du modèle : log-odds pour la régression logistique et
    LightGBM, probabilité pour la forêt aléatoire (sortie « raw » de TreeExplainer).
    """
    # Import local : shap est lourd à charger et n'est utile qu'à cette étape.
    import shap

    Xs = X_val.sample(min(n, len(X_val)), random_state=C.SEED)
    # Dernière étape du pipeline = le classifieur lui-même.
    est = pipe.steps[-1][1]
    Xt = _transform_for_estimator(pipe, Xs)
    # Choix de l'« explainer » adapté au type de modèle :
    # - LinearExplainer pour la régression logistique : calcul exact et rapide ; Xt sert
    #   de population de référence (le score « moyen » à partir duquel on mesure les écarts).
    # - TreeExplainer pour la forêt et LightGBM : algorithme exact propre aux arbres.
    if est.__class__.__name__ == "LogisticRegression":
        explainer = shap.LinearExplainer(est, Xt)
        sv = explainer.shap_values(Xt)
    else:
        explainer = shap.TreeExplainer(est)
        sv = explainer.shap_values(Xt)
        # Selon le modèle et la version de shap, le résultat pour un problème binaire est
        # une liste [classe 0, classe 1] ou un tableau 3D (lignes, variables, classes).
        # On garde dans les deux cas les contributions à la classe 1 (diabète).
        if isinstance(sv, list):
            sv = sv[1]
        elif sv.ndim == 3:
            sv = sv[:, :, 1]
    # Importance globale = moyenne sur les personnes de la valeur absolue (une contribution
    # négative compte autant qu'une positive).
    imp = pd.DataFrame(dict(variable=list(Xs.columns), shap_moy_abs=np.abs(sv).mean(axis=0)))
    # Beeswarm : un point par personne et par variable ; position = contribution SHAP,
    # couleur = valeur de la variable. On repasse Xt en DataFrame pour garder les noms de
    # colonnes (perdus après un StandardScaler). show=False permet d'enregistrer la figure.
    shap.summary_plot(sv, pd.DataFrame(np.asarray(Xt), columns=Xs.columns), show=False,
                      plot_size=(9, 7), max_display=len(Xs.columns))
    fig = plt.gcf()
    fig.suptitle("Valeurs SHAP — contribution de chaque variable au score de risque",
                 x=0.01, y=1.02, ha="left", fontsize=11)
    path = save(fig, "07_shap_beeswarm")
    return imp.sort_values("shap_moy_abs", ascending=False), path


def combined_importance(perm: pd.DataFrame, shp: pd.DataFrame) -> pd.DataFrame:
    """Fusionne les deux classements (permutation et SHAP) en un rang moyen.

    Paramètres : perm (sortie de permutation_ranking), shp (sortie de shap_ranking).
    Renvoie un DataFrame trié par rang_moyen croissant (1 = variable la plus importante),
    avec en plus la colonne « simplicite » du dictionnaire des données (auto-déclarable
    ou diagnostic antérieur), à titre d'information pour le rapport.
    """
    df = perm.merge(shp, on="variable")
    # On combine des RANGS et non des valeurs brutes : les deux mesures n'ont pas la même
    # unité (baisse d'AUC PR contre unité de sortie du modèle) : on ne peut pas les additionner.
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

    Paramètres : cfg (configuration de la phase 4), X, y (entraînement), k (plis ; main.py
    passe min(cv, 3) car la boucle compte une étape par variable, soit une vingtaine de
    validations croisées), verbose.

    Renvoie un DataFrame d'une ligne par taille de questionnaire (de toutes les variables
    candidates jusqu'à 1) :
    n_questions, auc_pr / auc_roc (moyennes) et leurs écarts-types, liste des variables
    et variable retirée à l'étape suivante.
    """
    current = [f for f in C.FEATURES if f not in C.EXCLUDE_FROM_QUESTIONNAIRE]
    rows = []
    while current:
        # (1) Performance de l'ensemble courant : nouveau pipeline (rééquilibrage compris)
        # entraîné sur les seules variables restantes, en validation croisée stratifiée.
        pipe = make_pipeline(cfg["modele"], cfg["strategie"])
        res = cross_validate(pipe, X[current], y, cv=cv_splitter(k),
                             scoring={"ap": "average_precision", "roc": "roc_auc"})
        ap, roc = res["test_ap"], res["test_roc"]
        # (2)-(3) Importance RECALCULÉE à chaque étape (élimination récursive) : quand une
        # variable part, une variable corrélée peut prendre le relais et devenir importante.
        # Un classement calculé une seule fois au début ne verrait pas ce report.
        # Paramètres allégés (3 répétitions, 10 000 lignes) car l'opération est répétée.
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
    borné à « une dizaine » de questions [k_min, k_max].

    Paramètres : curve (sortie de backward_elimination), target (taille visée, non
    utilisée dans le calcul actuel), tol (perte d'AUC PR acceptée, 0,01 par défaut),
    k_min et k_max (bornes du questionnaire).

    Renvoie un dictionnaire : n_questions retenu, k_tolerance (valeur avant bornage),
    AUC PR maximale, AUC PR et AUC ROC au nombre retenu, perte d'AUC PR et liste des
    variables. main.py l'écrit dans outputs/selection_questions.json.
    """
    best = curve["auc_pr"].max()
    # Toutes les tailles « presque aussi bonnes » que la meilleure ; on prend la plus petite
    # (principe de parcimonie : un questionnaire court est plus souvent rempli).
    ok = curve[curve["auc_pr"] >= best - tol]
    k_tol = int(ok["n_questions"].min())
    # Bornage : moins de 8 questions serait trop pauvre, plus de 12 trop long pour l'objectif
    # « une dizaine de questions ». Si k_tol sort de [8, 12], la perte réelle peut donc
    # dépasser (ou rester bien sous) la tolérance : elle est renvoyée dans perte_auc_pr.
    k = int(np.clip(k_tol, k_min, k_max))
    row = curve[curve["n_questions"] == k].iloc[0]
    return dict(n_questions=k, k_tolerance=k_tol, auc_pr_max=float(best),
                auc_pr_choisi=float(row["auc_pr"]), auc_roc_choisi=float(row["auc_roc"]),
                perte_auc_pr=float(best - row["auc_pr"]),
                variables=row["variables"].split(", "))


def fig_curve(curve: pd.DataFrame, choice: dict, prevalence: float):
    """Trace la courbe « nombre de questions / performance » (figure 08).

    Courbes AUC ROC et AUC PR (bande = ± un écart-type entre plis), ligne de référence
    « hasard » de l'AUC PR (égale à la prévalence) et repère vertical sur le nombre de
    questions retenu. Renvoie le chemin du PNG enregistré.
    """
    fig, ax = plt.subplots(figsize=(9, 4.3))
    c = curve.sort_values("n_questions")
    ax.plot(c.n_questions, c.auc_roc, color=ORANGE, lw=2, marker="o", ms=4, label="AUC ROC")
    ax.fill_between(c.n_questions, c.auc_roc - c.auc_roc_et, c.auc_roc + c.auc_roc_et,
                    color=ORANGE, alpha=0.15, lw=0)
    ax.plot(c.n_questions, c.auc_pr, color=BLUE, lw=2, marker="o", ms=4, label="AUC PR")
    ax.fill_between(c.n_questions, c.auc_pr - c.auc_pr_et, c.auc_pr + c.auc_pr_et,
                    color=BLUE, alpha=0.15, lw=0)
    # Un classement aléatoire obtient en moyenne une AUC PR égale à la part de positifs :
    # c'est le plancher auquel comparer la courbe bleue.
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
    """Trace les deux importances côte à côte (figure 09_importance_variables.png).

    Gauche : importance par permutation avec son écart-type ; droite : moyenne des
    |valeurs SHAP|. Les variables sont ordonnées par rang moyen (la plus importante en
    haut). Renvoie le chemin du PNG enregistré.
    """
    # Tri décroissant du rang : barh dessine de bas en haut, la variable de rang 1
    # se retrouve donc en haut du graphique.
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
