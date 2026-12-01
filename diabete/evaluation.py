"""Phase 6 — Choix du seuil sur la courbe précision / rappel (prédictions hors-pli de
l'entraînement) puis évaluation UNIQUE sur le jeu de test.

Rôle dans le projet
-------------------
- Reçoit : la configuration retenue en phase 4 (cfg), la liste des variables du
  questionnaire choisie en phase 5 (features), le jeu d'entraînement et le jeu de test.
- Produit :
    * le seuil de décision (probabilité au-delà de laquelle on dit « à risque ») ;
    * les métriques finales sur le test, au seuil retenu et au seuil par défaut 0,5 ;
    * models/modele_final.joblib : le pipeline complet entraîné (rééquilibrage,
      éventuelle standardisation et modèle), prêt à appeler predict_proba ;
    * models/metadata.json : modèle, stratégie, variables, seuil, métriques, tailles des
      jeux et versions des bibliothèques (lu par l'application Streamlit) ;
    * outputs/tables/evaluation_test.csv, figures 10_choix_seuil.png et
      11_evaluation_test.png ;
    * outputs/TEST_DEJA_EVALUE.lock : fichier verrou daté (voir final_evaluation).
- Appelé par : main.py (phase 6). L'application app/streamlit_app.py charge ensuite
  le modèle et metadata.json (dont le seuil) pour noter les réponses au questionnaire.

Pourquoi un seuil différent de 0,5 ?
------------------------------------
predict() classe « positif » si la probabilité dépasse 0,5. Avec 14 % de positifs, ce
seuil laisse passer beaucoup de diabétiques. Pour un dépistage, rater un malade (faux
négatif) coûte plus cher qu'une fausse alerte (faux positif) : on fixe donc le seuil pour
atteindre un rappel d'au moins 80 % (C.TARGET_RECALL), en acceptant moins de précision.
"""
from __future__ import annotations

import json
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score, fbeta_score,
                             precision_recall_curve, precision_score, recall_score,
                             roc_auc_score, roc_curve)
from sklearn.model_selection import cross_val_predict

from . import config as C
from .modeling import MODELS, STRATEGIES, cv_splitter, make_pipeline
from .plotting import BLUE, ORANGE, INK, INK2, save, style_axes, plt

# Fichier verrou : sa simple présence signifie « le test a déjà été évalué ».
# Il contient la date et l'heure de cette évaluation.
LOCK = C.OUT_DIR / "TEST_DEJA_EVALUE.lock"


def oof_probabilities(cfg, features, X_train, y_train, k=C.CV_FOLDS):
    """Probabilités « hors-pli » (out-of-fold) de diabète pour chaque ligne d'entraînement.

    cross_val_predict découpe l'entraînement en k plis ; chaque pli est prédit par un
    modèle entraîné sur les k-1 autres. Chaque personne reçoit donc une probabilité
    calculée par un modèle qui ne l'a JAMAIS vue, comme ce sera le cas en usage réel.

    Pourquoi ne pas prédire l'entraînement avec un modèle entraîné dessus ? Ses
    probabilités seraient trop confiantes (le modèle a mémorisé ces personnes) et le seuil
    choisi serait faux. Et pourquoi pas sur le test ? Parce que le test doit rester
    réservé à la mesure finale : y choisir le seuil reviendrait à régler le modèle sur lui.

    Paramètres : cfg (modèle et stratégie), features (variables du questionnaire),
    X_train, y_train, k (nombre de plis).
    Renvoie un tableau NumPy de probabilités de la classe 1, une par ligne de X_train.
    """
    pipe = make_pipeline(cfg["modele"], cfg["strategie"])
    # predict_proba renvoie deux colonnes (classe 0, classe 1) : [:, 1] garde la seconde.
    return cross_val_predict(pipe, X_train[features], y_train, cv=cv_splitter(k),
                             method="predict_proba")[:, 1]


def choose_threshold(y, proba, target_recall=C.TARGET_RECALL) -> dict:
    """Seuil le plus élevé (donc la meilleure précision) qui garantit rappel ≥ cible.
    On calcule aussi, pour comparaison, le seuil qui maximise F2 (rappel 2 fois plus
    important que la précision).

    Paramètres : y (vraies étiquettes), proba (probabilités hors-pli), target_recall.
    Renvoie un dictionnaire : seuil retenu avec rappel et précision hors-pli associés,
    seuil F2 avec ses rappel et précision, et rappel cible.
    """
    # precision_recall_curve teste chaque probabilité distincte comme seuil et renvoie,
    # pour chacun, la précision et le rappel obtenus. thr est trié par ordre croissant.
    prec, rec, thr = precision_recall_curve(y, proba)
    # prec et rec ont un élément de plus que thr (point final précision 1, rappel 0,
    # sans seuil associé) : on le retire pour que l'indice i désigne le même seuil partout.
    prec, rec = prec[:-1], rec[:-1]  # alignement sur thr
    # Monter le seuil fait baisser le rappel (moins de personnes signalées). Parmi les
    # seuils qui respectent rappel ≥ cible, on prend le plus haut : c'est celui qui
    # produit le moins de fausses alertes tout en tenant l'objectif.
    ok = np.where(rec >= target_recall)[0]
    i = ok[-1]  # les seuils sont croissants : dernier indice = seuil le plus haut
    # F-beta avec beta = 2 : (1 + 4) * P * R / (4 * P + R). Le np.where évite une division
    # par zéro quand P = R = 0. Ce seuil n'est pas utilisé : il sert de point de comparaison.
    f2 = (5 * prec * rec) / np.where(4 * prec + rec == 0, 1, 4 * prec + rec)
    j = int(np.nanargmax(f2))
    return dict(seuil=float(thr[i]), rappel_oof=float(rec[i]), precision_oof=float(prec[i]),
                seuil_f2=float(thr[j]), rappel_f2=float(rec[j]), precision_f2=float(prec[j]),
                rappel_cible=target_recall)


def metrics_at(y, proba, thr) -> dict:
    """Calcule toutes les métriques de classification pour un seuil donné.

    Paramètres : y (vraies étiquettes), proba (probabilités de la classe 1), thr (seuil).
    Renvoie un dictionnaire : matrice de confusion (VP, FP, FN, VN), rappel, précision,
    spécificité, F1, F2, AUC ROC, AUC PR, prévalence réelle et part de personnes
    signalées « à risque ». Les deux AUC ne dépendent pas du seuil.
    """
    # Une personne est signalée « à risque » si sa probabilité atteint le seuil.
    pred = (proba >= thr).astype(int)
    # Pour des étiquettes 0/1, ravel() de la matrice de confusion donne VN, FP, FN, VP.
    tn, fp, fn, tp = confusion_matrix(y, pred).ravel()
    # rappel = VP / (VP + FN) : part des diabétiques effectivement détectés ;
    # précision = VP / (VP + FP) : part de vrais diabétiques parmi les alertes ;
    # spécificité = VN / (VN + FP) : part des non-diabétiques correctement rassurés.
    return dict(seuil=thr, VP=int(tp), FP=int(fp), FN=int(fn), VN=int(tn),
                rappel=recall_score(y, pred), precision=precision_score(y, pred),
                specificite=tn / (tn + fp), f1=f1_score(y, pred), f2=fbeta_score(y, pred, beta=2),
                auc_roc=roc_auc_score(y, proba), auc_pr=average_precision_score(y, proba),
                prevalence=float(np.mean(y)),
                taux_positifs_predits=float(pred.mean()))


def fig_threshold(y, proba, thr_info):
    """Trace la figure 10_choix_seuil.png à partir des probabilités hors-pli.

    Gauche : courbe précision / rappel avec le point du seuil retenu et la ligne de la
    prévalence (niveau d'un classement au hasard). Droite : précision et rappel en
    fonction du seuil, avec le seuil retenu en pointillés. Renvoie le chemin du PNG.
    """
    prec, rec, thr = precision_recall_curve(y, proba)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    ax = axes[0]
    ax.plot(rec, prec, color=BLUE, lw=2)
    ax.scatter([thr_info["rappel_oof"]], [thr_info["precision_oof"]], s=60, color=ORANGE,
               zorder=3, edgecolor="white", lw=1.5)
    ax.annotate(f"Seuil retenu = {thr_info['seuil']:.3f}\nrappel {thr_info['rappel_oof']:.2f}, "
                f"précision {thr_info['precision_oof']:.2f}",
                xy=(thr_info["rappel_oof"], thr_info["precision_oof"]),
                xytext=(0.35, 0.75), fontsize=8, arrowprops=dict(arrowstyle="->", color=INK2))
    ax.axhline(np.mean(y), color=INK2, ls=":", lw=1)
    ax.set_xlabel("Rappel")
    ax.set_ylabel("Précision")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_title("Courbe précision / rappel (hors-pli, entraînement)", loc="left")
    style_axes(ax, grid="both")
    ax = axes[1]
    # prec[:-1] et rec[:-1] : même alignement sur thr que dans choose_threshold.
    ax.plot(thr, prec[:-1], color=BLUE, lw=2, label="Précision")
    ax.plot(thr, rec[:-1], color=ORANGE, lw=2, label="Rappel")
    ax.axvline(thr_info["seuil"], color=INK2, ls="--", lw=1)
    ax.set_xlabel("Seuil de décision")
    ax.set_ylim(0, 1)
    ax.legend(loc="center right")
    ax.set_title("Précision et rappel selon le seuil", loc="left")
    style_axes(ax, grid="y")
    fig.tight_layout()
    return save(fig, "10_choix_seuil")


def fig_test(y, proba, m):
    """Trace la figure 11_evaluation_test.png (résultats sur le jeu de test).

    Trois panneaux : matrice de confusion au seuil retenu (effectifs et pourcentages),
    courbe ROC et courbe précision / rappel avec le point de fonctionnement retenu.
    Paramètres : y, proba (test), m (sortie de metrics_at). Renvoie le chemin du PNG.
    """
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
    # Disposition classique : lignes = classe réelle, colonnes = classe prédite.
    cm = np.array([[m["VN"], m["FP"]], [m["FN"], m["VP"]]])
    ax = axes[0]
    ax.imshow(cm, cmap=plt.matplotlib.colors.LinearSegmentedColormap.from_list(
        "b", ["#f3f2ef", BLUE]))
    for i in range(2):
        for j in range(2):
            # Effectif avec espace comme séparateur de milliers (usage français), puis
            # pourcentage de l'ensemble du test ; texte blanc sur les cases foncées.
            ax.text(j, i, f"{cm[i, j]:,}".replace(",", " ") + f"\n({100 * cm[i, j] / cm.sum():.1f} %)",
                    ha="center", va="center", fontsize=10,
                    color="white" if cm[i, j] > cm.max() * 0.6 else INK)
    ax.set_xticks([0, 1], ["Prédit : non", "Prédit : à risque"])
    ax.set_yticks([0, 1], ["Réel : non", "Réel : diabète"])
    ax.set_title(f"Matrice de confusion (seuil {m['seuil']:.3f})", loc="left")
    # Courbe ROC : rappel (taux de vrais positifs) contre taux de faux positifs ;
    # la diagonale pointillée correspond à un classement au hasard.
    fpr, tpr, _ = roc_curve(y, proba)
    axes[1].plot(fpr, tpr, color=BLUE, lw=2)
    axes[1].plot([0, 1], [0, 1], color=INK2, ls=":", lw=1)
    axes[1].set_title(f"Courbe ROC — AUC {m['auc_roc']:.3f}", loc="left")
    axes[1].set_xlabel("Taux de faux positifs")
    axes[1].set_ylabel("Rappel")
    # Courbe précision / rappel : la ligne horizontale (prévalence) est le niveau du hasard.
    p, r, _ = precision_recall_curve(y, proba)
    axes[2].plot(r, p, color=BLUE, lw=2)
    axes[2].axhline(m["prevalence"], color=INK2, ls=":", lw=1)
    axes[2].scatter([m["rappel"]], [m["precision"]], s=60, color=ORANGE, zorder=3,
                    edgecolor="white", lw=1.5)
    axes[2].set_title(f"Courbe précision / rappel — AUC PR {m['auc_pr']:.3f}", loc="left")
    axes[2].set_xlabel("Rappel")
    axes[2].set_ylabel("Précision")
    for ax in axes[1:]:
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        style_axes(ax, grid="both")
    fig.suptitle("Évaluation finale sur le jeu de test (utilisé une seule fois)", x=0.01, y=1.02,
                 ha="left", fontsize=11)
    fig.tight_layout()
    return save(fig, "11_evaluation_test")


def final_evaluation(cfg, features, X_train, y_train, X_test, y_test, force=False,
                     sample_mode=False, verbose=True):
    """Choisit le seuil, entraîne le modèle final, l'évalue UNE fois sur le test et le sauve.

    Paramètres
    ----------
    cfg : configuration de la phase 4 ({"modele", "strategie", ...}).
    features : variables du questionnaire retenues en phase 5.
    X_train, y_train, X_test, y_test : jeux d'entraînement et de test.
    force : True (option --force-test de main.py) pour passer outre le verrou.
    sample_mode : True en mode échantillon (--sample) ; le verrou n'est alors ni vérifié
        ni écrit, car ces résultats ne sont qu'indicatifs.
    verbose : affiche le résumé des métriques du test.

    Renvoie le dictionnaire de métadonnées, également écrit dans models/metadata.json.
    Lève RuntimeError si le test a déjà été évalué (verrou présent) sans force.
    """
    # Garde-fou : le test n'est évalué qu'une fois. Si l'on regarde le score du test, puis
    # qu'on change un réglage et qu'on recommence, le test finit par guider les choix :
    # il ne mesure plus la performance sur des données vraiment nouvelles et le score
    # annoncé devient optimiste. Le verrou rend cette règle concrète.
    if LOCK.exists() and not force and not sample_mode:
        raise RuntimeError(
            f"Le jeu de test a déjà été évalué ({LOCK.read_text().strip()}). "
            "Le réévaluer après avoir ajusté des choix revient à apprendre sur le test. "
            "Utilisez --force-test uniquement si vous savez pourquoi.")

    # 1) Seuil choisi SANS le test : prédictions hors-pli sur l'entraînement
    proba_oof = oof_probabilities(cfg, features, X_train, y_train)
    thr = choose_threshold(y_train, proba_oof)
    fig_threshold(y_train, proba_oof, thr)

    # 2) Modèle final réentraîné sur tout l'entraînement
    # (les modèles de la validation croisée n'ont vu que k-1 plis ; le modèle livré profite
    # de toutes les données d'entraînement, avec exactement la même recette).
    pipe = make_pipeline(cfg["modele"], cfg["strategie"]).fit(X_train[features], y_train)

    # 3) Évaluation unique sur le test
    # Le seuil est figé avant cette étape ; le test ne sert qu'à mesurer. Le seuil 0,5 est
    # aussi évalué, pour montrer dans le rapport l'effet du choix du seuil.
    proba_test = pipe.predict_proba(X_test[features])[:, 1]
    m = metrics_at(y_test, proba_test, thr["seuil"])
    m_default = metrics_at(y_test, proba_test, 0.5)
    fig_test(y_test, proba_test, m)
    # Pose du verrou (date et heure ISO) juste après l'utilisation du test.
    if not sample_mode:
        LOCK.write_text(datetime.now().isoformat(timespec="seconds"))

    # 4) Sauvegarde du modèle et des métadonnées pour l'application
    # joblib sérialise tout le pipeline entraîné (compress=3 : compression modérée pour
    # réduire la taille du fichier). Les échantillonneurs restent dans le pipeline mais
    # sont ignorés par predict_proba, donc l'application peut l'utiliser tel quel.
    C.MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipe, C.MODEL_DIR / "modele_final.joblib", compress=3)
    # Versions des bibliothèques notées dans les métadonnées : un fichier joblib ne se
    # recharge de façon fiable qu'avec les mêmes versions que celles de l'entraînement.
    import sklearn, imblearn, lightgbm  # noqa: E401
    meta = dict(
        date=datetime.now().isoformat(timespec="seconds"),
        modele=cfg["modele"], modele_libelle=MODELS[cfg["modele"]],
        strategie=cfg["strategie"], strategie_libelle=STRATEGIES[cfg["strategie"]],
        variables=features, seuil=thr["seuil"], choix_seuil=thr,
        metriques_test=m, metriques_test_seuil_05=m_default,
        n_entrainement=int(len(y_train)), n_test=int(len(y_test)),
        mode_echantillon=sample_mode,
        versions=dict(scikit_learn=sklearn.__version__, imbalanced_learn=imblearn.__version__,
                      lightgbm=lightgbm.__version__),
    )
    # ensure_ascii=False garde les accents lisibles ; default=float convertit en float les
    # valeurs que json ne sait pas écrire seul (certains nombres NumPy).
    (C.MODEL_DIR / "metadata.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False,
                                                         default=float))
    # Tableau pour le rapport : une ligne au seuil retenu, une ligne au seuil 0,5.
    pd.DataFrame([{"configuration": f"seuil retenu ({m['seuil']:.3f})", **m},
                  {"configuration": "seuil par défaut (0,5)", **m_default}]).to_csv(
        C.TAB_DIR / "evaluation_test.csv", index=False)
    if verbose:
        print(f"  Seuil {thr['seuil']:.3f} → test : rappel {m['rappel']:.3f}, précision "
              f"{m['precision']:.3f}, AUC PR {m['auc_pr']:.3f}, AUC ROC {m['auc_roc']:.3f}")
    return meta
