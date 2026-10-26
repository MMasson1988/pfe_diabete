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
from __future__ import annotations

import argparse
import json
import time

import pandas as pd

from diabete import config as C
from diabete import data, eda, evaluation, modeling, reduction


def phase1(df):
    print("\n[Phase 1] Données et dictionnaire")
    dico = data.data_dictionary(df)
    dico.to_csv(C.TAB_DIR / "dictionnaire_donnees.csv", index=False)
    print(f"  {df.shape[0]:,} observations, {len(C.FEATURES)} variables explicatives".replace(",", " "))
    return dico


def phase2(df):
    print("\n[Phase 2] Analyse exploratoire")
    return eda.run_eda(df)


def phase34(X_train, y_train, cv):
    print("\n[Phases 3-4] Rééquilibrage et modélisation (validation croisée stratifiée)")
    res = modeling.compare_models(X_train, y_train, k=cv)
    res.round(4).to_csv(C.TAB_DIR / "comparaison_modeles.csv", index=False)
    modeling.fig_comparison(res)
    best = modeling.best_config(res)
    (C.OUT_DIR / "meilleure_config.json").write_text(json.dumps(best, indent=2))
    print(f"  → retenu : {modeling.MODELS[best['modele']]} + {best['strategie']} "
          f"(AUC PR {best['auc_pr']:.4f})")
    return best


def phase5(cfg, X_train, y_train, cv):
    print("\n[Phase 5] Réduction du questionnaire")
    perm, pipe, X_val = reduction.permutation_ranking(cfg, X_train, y_train, C.FEATURES)
    shp, _ = reduction.shap_ranking(pipe, X_val)
    imp = reduction.combined_importance(perm, shp)
    imp.round(5).to_csv(C.TAB_DIR / "importance_variables.csv", index=False)
    reduction.fig_importance(imp)
    curve = reduction.backward_elimination(cfg, X_train, y_train, k=min(cv, 3))
    curve.round(4).to_csv(C.TAB_DIR / "courbe_questions_performance.csv", index=False)
    choice = reduction.choose_k(curve)
    reduction.fig_curve(curve, choice, float(y_train.mean()))
    (C.OUT_DIR / "selection_questions.json").write_text(
        json.dumps(choice, indent=2, ensure_ascii=False))
    print(f"  → {choice['n_questions']} questions : {', '.join(choice['variables'])}")
    return choice


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--phases", nargs="+", default=["1", "2", "3", "4", "5", "6"])
    ap.add_argument("--data", default=str(C.RAW_FILE), help="chemin du CSV binaire non équilibré")
    ap.add_argument("--sample", type=int, default=None,
                    help="sous-échantillon stratifié pour tester le code rapidement")
    ap.add_argument("--cv", type=int, default=C.CV_FOLDS, help="nombre de plis (défaut 5)")
    ap.add_argument("--force-test", action="store_true",
                    help="autorise une nouvelle évaluation du jeu de test (déconseillé)")
    args = ap.parse_args()
    phases = set(args.phases)
    C.ensure_dirs()
    t0 = time.time()

    df = data.load_data(args.data, sample=args.sample)
    if args.sample:
        print(f"⚠ MODE ÉCHANTILLON ({args.sample} lignes) : résultats indicatifs uniquement.")
    X_train, X_test, y_train, y_test = data.split(df)
    print(f"Entraînement : {len(y_train):,} | Test : {len(y_test):,} (mis de côté)".replace(",", " "))

    if "1" in phases:
        phase1(df)
    if "2" in phases:
        phase2(df)  # EDA descriptive sur tout le jeu (aucune décision de modélisation n'en dépend)

    cfg_path = C.OUT_DIR / "meilleure_config.json"
    if phases & {"3", "4"}:
        cfg = phase34(X_train, y_train, args.cv)
    elif cfg_path.exists():
        cfg = json.loads(cfg_path.read_text())
    else:
        cfg = None

    sel_path = C.OUT_DIR / "selection_questions.json"
    if "5" in phases:
        if cfg is None:
            raise SystemExit("Lancez d'abord les phases 3-4.")
        choice = phase5(cfg, X_train, y_train, args.cv)
    elif sel_path.exists():
        choice = json.loads(sel_path.read_text())
    else:
        choice = None

    if "6" in phases:
        if cfg is None or choice is None:
            raise SystemExit("Lancez d'abord les phases 3 à 5.")
        print("\n[Phase 6] Seuil et évaluation finale")
        evaluation.final_evaluation(cfg, choice["variables"], X_train, y_train, X_test, y_test,
                                    force=args.force_test, sample_mode=bool(args.sample))

    print(f"\nTerminé en {(time.time() - t0) / 60:.1f} min. Résultats : {C.OUT_DIR}")


if __name__ == "__main__":
    pd.set_option("display.width", 140)
    main()
