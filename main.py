"""
Pipeline complet du PFE « Diabète silencieux : démasquer la maladie en 10 questions ».

Exemples :
    python main.py                        # phases 1 à 6, jeu complet (résultats du mémoire)
    python main.py --phases 1 2           # données + analyse exploratoire seulement
    python main.py --sample 30000 --cv 3  # test rapide du code (résultats NON utilisables)
    python main.py --phases 5 6           # reprend à partir des résultats déjà sauvegardés

Chaque phase écrit ses tables dans outputs/tables, ses figures dans outputs/figures ;
la phase 6 écrit le modèle et ses métadonnées dans models/ pour l'application Streamlit.
"""
# ======================================================================================
# RÔLE DE CE FICHIER : point d'entrée unique (« chef d'orchestre ») du projet.
#
# Remarque : la docstring ci-dessus n'est pas qu'un commentaire. Elle est réutilisée
# telle quelle comme texte d'aide de la ligne de commande (argparse, description=__doc__),
# ce qui explique qu'elle contienne des exemples d'appel. Les explications pédagogiques
# sont donc placées ici, en commentaires, pour ne pas modifier l'aide affichée.
#
# Ce fichier ne contient presque aucun calcul : il enchaîne les phases du projet en
# appelant les modules du package `diabete/` :
#   Phase 1   -> diabete/data.py        chargement, contrôle, dictionnaire des données
#   Phase 2   -> diabete/eda.py         analyse exploratoire (tables + figures)
#   Phases 3-4-> diabete/modeling.py    rééquilibrage + comparaison de modèles (CV)
#   Phase 5   -> diabete/reduction.py   choix des ~10 questions du questionnaire
#   Phase 6   -> diabete/evaluation.py  choix du seuil + évaluation unique sur le test
#   Partout   -> diabete/config.py      chemins, graine aléatoire, listes de variables
#
# ENTRÉE  : le CSV BRFSS 2015 non équilibré (data/diabetes_binary_health_indicators_...).
# SORTIES : outputs/tables/*.csv, outputs/figures/*.png, outputs/*.json (décisions
#           intermédiaires réutilisables) et models/ (modèle + metadata.json).
# UTILISÉ PAR : personne en import ; on le lance en ligne de commande. Ses sorties
#               dans models/ sont lues par app/streamlit_app.py.
#
# Principe méthodologique central : le jeu de test est séparé DÈS LE DÉBUT (data.split)
# et n'est utilisé qu'en phase 6. Toutes les décisions (modèle, rééquilibrage,
# variables, seuil) sont prises sur l'entraînement, par validation croisée.
# ======================================================================================
# Permet d'écrire des annotations de type modernes (ex. `int | None`) même sur des
# versions de Python plus anciennes : les annotations ne sont plus évaluées à l'exécution.
from __future__ import annotations

import argparse
import json
import time

import pandas as pd

# `C` est un alias court : on écrit C.TAB_DIR, C.FEATURES... partout dans le fichier.
# Les modules du package sont importés par nom ; chacun correspond à une ou deux phases.
from diabete import config as C
from diabete import data, eda, evaluation, modeling, reduction


def phase1(df):
    """Phase 1 : produit et sauvegarde le dictionnaire des données.

    Paramètre : df, le DataFrame complet (cible + 21 variables) renvoyé par data.load_data.
    Écrit outputs/tables/dictionnaire_donnees.csv et renvoie ce dictionnaire (DataFrame).
    """
    print("\n[Phase 1] Données et dictionnaire")
    dico = data.data_dictionary(df)
    # index=False : on n'écrit pas l'index pandas (0, 1, 2...) comme colonne du CSV.
    dico.to_csv(C.TAB_DIR / "dictionnaire_donnees.csv", index=False)
    # Le format `:,` insère des virgules de milliers ; on les remplace par des espaces
    # pour obtenir la typographie française (253 680 au lieu de 253,680).
    print(f"  {df.shape[0]:,} observations, {len(C.FEATURES)} variables explicatives".replace(",", " "))
    return dico


def phase2(df):
    """Phase 2 : lance toute l'analyse exploratoire (statistiques, tests, figures).

    Paramètre : df, le DataFrame complet. Renvoie le dictionnaire de résultats
    produit par eda.run_eda (les tables et figures sont écrites sur disque).
    """
    print("\n[Phase 2] Analyse exploratoire")
    return eda.run_eda(df)


def phase34(X_train, y_train, cv):
    """Phases 3 et 4 : compare toutes les combinaisons modèle x stratégie de rééquilibrage.

    Paramètres : X_train, y_train (entraînement uniquement, jamais le test) et cv,
    le nombre de plis de la validation croisée stratifiée.
    Écrit le tableau comparatif, sa figure et outputs/meilleure_config.json.
    Renvoie la meilleure configuration sous forme de dictionnaire
    (clés : modele, strategie, auc_pr, auc_roc).
    """
    print("\n[Phases 3-4] Rééquilibrage et modélisation (validation croisée stratifiée)")
    # Chaque combinaison est évaluée par validation croisée sur l'entraînement seul :
    # le rééquilibrage (SMOTE, sous-échantillonnage) est placé DANS un Pipeline, donc
    # appliqué uniquement aux plis d'apprentissage, jamais au pli de validation.
    res = modeling.compare_models(X_train, y_train, k=cv)
    res.round(4).to_csv(C.TAB_DIR / "comparaison_modeles.csv", index=False)
    modeling.fig_comparison(res)
    # Critère de choix : l'AUC PR (aire sous la courbe précision/rappel), plus pertinente
    # que l'exactitude quand seulement 13,9 % des individus sont positifs.
    best = modeling.best_config(res)
    # On sauvegarde la décision en JSON pour pouvoir relancer les phases 5-6 plus tard
    # sans refaire cette étape, qui est la plus longue.
    (C.OUT_DIR / "meilleure_config.json").write_text(json.dumps(best, indent=2))
    print(f"  → retenu : {modeling.MODELS[best['modele']]} + {best['strategie']} "
          f"(AUC PR {best['auc_pr']:.4f})")
    return best


def phase5(cfg, X_train, y_train, cv):
    """Phase 5 : réduit le questionnaire à une dizaine de questions.

    Paramètres : cfg (configuration retenue en phases 3-4), X_train, y_train
    (entraînement uniquement) et cv (nombre de plis, plafonné à 3 ici pour le temps
    de calcul). Écrit les tables d'importance et la courbe « nombre de questions /
    performance », ainsi que outputs/selection_questions.json.
    Renvoie un dictionnaire contenant au moins n_questions et la liste variables.
    """
    print("\n[Phase 5] Réduction du questionnaire")
    # Deux mesures d'importance complémentaires, calculées sur un sous-découpage de
    # l'entraînement (le test reste intact) :
    #   - permutation : perte d'AUC PR quand on mélange au hasard une variable ;
    #   - SHAP : contribution moyenne (en valeur absolue) de chaque variable aux prédictions.
    perm, pipe, X_val = reduction.permutation_ranking(cfg, X_train, y_train, C.FEATURES)
    # `_` reçoit la figure « beeswarm » de SHAP, inutile ici : convention Python pour
    # signaler qu'on ignore volontairement une valeur renvoyée.
    shp, _ = reduction.shap_ranking(pipe, X_val)
    imp = reduction.combined_importance(perm, shp)
    imp.round(5).to_csv(C.TAB_DIR / "importance_variables.csv", index=False)
    reduction.fig_importance(imp)
    # Élimination descendante : on retire les variables une à une et on mesure l'AUC PR
    # à chaque étape. min(cv, 3) limite le coût, car on refait une CV par étape.
    curve = reduction.backward_elimination(cfg, X_train, y_train, k=min(cv, 3))
    curve.round(4).to_csv(C.TAB_DIR / "courbe_questions_performance.csv", index=False)
    # choose_k retient le plus petit nombre de questions dont la performance reste
    # proche du meilleur score (tolérance C.PR_AUC_TOLERANCE), puis le borne entre 8 et 12
    # questions pour rester sur « une dizaine ».
    choice = reduction.choose_k(curve)
    # float(y_train.mean()) = prévalence (proportion de 1) : sert de ligne de référence
    # sur la figure, car c'est l'AUC PR d'un classifieur qui répondrait au hasard.
    reduction.fig_curve(curve, choice, float(y_train.mean()))
    # ensure_ascii=False : conserve les accents lisibles dans le fichier JSON.
    (C.OUT_DIR / "selection_questions.json").write_text(
        json.dumps(choice, indent=2, ensure_ascii=False))
    print(f"  → {choice['n_questions']} questions : {', '.join(choice['variables'])}")
    return choice


def main():
    """Lit les options de la ligne de commande puis exécute les phases demandées.

    Les phases 3-4 et 5 sauvegardent leurs décisions en JSON ; si on ne les relance
    pas, main() relit ces fichiers, ce qui permet de reprendre le pipeline en cours
    de route (ex. `--phases 5 6`). Ne renvoie rien.
    """
    # --- Définition des options de la ligne de commande (module standard argparse) ---
    # RawTextHelpFormatter conserve les retours à la ligne de la docstring dans --help.
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    # nargs="+" : l'option accepte une ou plusieurs valeurs (ex. --phases 1 2).
    # Les phases sont gardées sous forme de CHAÎNES ("1", "2"...), d'où les tests
    # `"1" in phases` plus bas.
    ap.add_argument("--phases", nargs="+", default=["1", "2", "3", "4", "5", "6"])
    ap.add_argument("--data", default=str(C.RAW_FILE), help="chemin du CSV binaire non équilibré")
    ap.add_argument("--sample", type=int, default=None,
                    help="sous-échantillon stratifié pour tester le code rapidement")
    ap.add_argument("--cv", type=int, default=C.CV_FOLDS, help="nombre de plis (défaut 5)")
    # action="store_true" : drapeau sans valeur, False par défaut, True s'il est présent.
    # Il sert à lever le verrou qui empêche d'évaluer deux fois le jeu de test.
    ap.add_argument("--force-test", action="store_true",
                    help="autorise une nouvelle évaluation du jeu de test (déconseillé)")
    args = ap.parse_args()
    # Un ensemble (set) permet des tests d'appartenance rapides et l'intersection `&`.
    phases = set(args.phases)
    C.ensure_dirs()
    t0 = time.time()

    # --- Chargement puis séparation entraînement / test (faite UNE fois, ici) ---
    # Le découpage est fait avant toute phase de modélisation : le test (20 %) est ainsi
    # mis de côté dès le départ et n'influence aucun choix (pas de fuite de données).
    df = data.load_data(args.data, sample=args.sample)
    if args.sample:
        print(f"⚠ MODE ÉCHANTILLON ({args.sample} lignes) : résultats indicatifs uniquement.")
    # Découpage stratifié et reproductible (random_state=C.SEED) : relancer le script
    # redonne exactement les mêmes individus dans le test.
    X_train, X_test, y_train, y_test = data.split(df)
    print(f"Entraînement : {len(y_train):,} | Test : {len(y_test):,} (mis de côté)".replace(",", " "))

    if "1" in phases:
        phase1(df)
    if "2" in phases:
        phase2(df)  # EDA descriptive sur tout le jeu (aucune décision de modélisation n'en dépend)

    # --- Phases 3-4 : soit on les exécute, soit on relit leur résultat sauvegardé ---
    cfg_path = C.OUT_DIR / "meilleure_config.json"
    # `phases & {"3", "4"}` est l'intersection de deux ensembles : elle est non vide
    # (donc « vraie ») si l'utilisateur a demandé la phase 3 OU la phase 4.
    if phases & {"3", "4"}:
        cfg = phase34(X_train, y_train, args.cv)
    elif cfg_path.exists():
        cfg = json.loads(cfg_path.read_text())
    else:
        cfg = None

    # --- Phase 5 : même logique « exécuter ou relire » ---
    sel_path = C.OUT_DIR / "selection_questions.json"
    if "5" in phases:
        # La phase 5 a besoin du modèle choisi en phases 3-4 : on arrête proprement
        # (SystemExit affiche le message sans trace d'erreur) s'il n'existe pas encore.
        if cfg is None:
            raise SystemExit("Lancez d'abord les phases 3-4.")
        choice = phase5(cfg, X_train, y_train, args.cv)
    elif sel_path.exists():
        choice = json.loads(sel_path.read_text())
    else:
        choice = None

    # --- Phase 6 : seul endroit du pipeline où X_test et y_test sont utilisés ---
    if "6" in phases:
        if cfg is None or choice is None:
            raise SystemExit("Lancez d'abord les phases 3 à 5.")
        print("\n[Phase 6] Seuil et évaluation finale")
        # Le seuil est choisi sur des prédictions hors-pli de l'ENTRAÎNEMENT, puis le
        # modèle réentraîné est évalué une seule fois sur le test. Un fichier verrou
        # empêche une seconde évaluation, sauf --force-test ou mode échantillon.
        evaluation.final_evaluation(cfg, choice["variables"], X_train, y_train, X_test, y_test,
                                    force=args.force_test, sample_mode=bool(args.sample))

    print(f"\nTerminé en {(time.time() - t0) / 60:.1f} min. Résultats : {C.OUT_DIR}")


# Ce bloc ne s'exécute que si on lance `python main.py`, pas si on importe le fichier.
if __name__ == "__main__":
    # Élargit l'affichage des DataFrame dans la console pour éviter les retours à la ligne.
    pd.set_option("display.width", 140)
    main()
