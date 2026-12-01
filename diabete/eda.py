"""Phase 2 — Analyse exploratoire : qualité, déséquilibre, taux de diabète,
corrélations de Spearman et tests du khi-deux.

Rôle dans le pipeline
---------------------
Ce module vient juste après le chargement des données (phase 1). Il décrit le jeu
BRFSS 2015 (253 680 adultes, 21 variables explicatives, cible binaire ``Diabetes_binary``)
AVANT toute modélisation, pour répondre à trois questions :

1. Les données sont-elles propres ? (valeurs manquantes, doublons, déséquilibre des classes)
2. Quelles variables semblent liées au diabète ? (taux par modalité, Spearman, khi-deux)
3. Quelle est la force de ces liens ? (V de Cramér, effet rang-bisérial de Mann-Whitney)

Entrée : un DataFrame pandas (une ligne par répondant, colonnes ``C.TARGET`` + ``C.FEATURES``).

Sorties (écrites par ``run_eda``) :
- tables CSV dans ``outputs/tables/`` : ``eda_statistiques_descriptives.csv``,
  ``eda_taux_par_variable.csv``, ``eda_spearman_matrice.csv``, ``eda_spearman_cible.csv``,
  ``eda_khi2.csv``, ``eda_mann_whitney.csv``, ``eda_qualite.csv`` ;
- figures PNG dans ``outputs/figures/`` : ``01_repartition_cible`` à ``05_variables_continues``.

Utilisé par : ``main.py`` (appel de ``run_eda``) et le notebook
``notebooks/01_donnees_et_analyse_exploratoire.ipynb``, qui réutilise ses fonctions.
Les graphiques eux-mêmes sont délégués à ``plotting.py`` (fonctions ``tracer_*``).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats  # scipy.stats : tests statistiques (Spearman, khi-deux, Mann-Whitney)

# « C » est un alias court : C.TARGET, C.FEATURES, C.TAB_DIR... viennent de config.py.
from . import config as C
from .plotting import (plt, save, tracer_boites_par_groupe, tracer_correlation_cible,
                       tracer_matrice_correlation, tracer_repartition_cible,
                       tracer_taux_par_modalite, tracer_v_cramer)

# Découpage lisible des variables continues (utilisé pour les taux et le khi-deux)
# Format : variable -> (bornes des classes, libellés des classes). Il y a toujours
# un libellé de moins que de bornes (6 intervalles pour 7 bornes, etc.).
# - BMI : seuils de l'OMS (maigreur < 18,5 ; normal ; surpoids ≥ 25 ; obésité ≥ 30, 35, 40).
#   On réutilise des seuils médicaux reconnus plutôt que des quantiles : les classes
#   ont un sens clinique et les résultats se lisent directement (« obésité II »).
# - MentHlth / PhysHlth : nombre de jours (0 à 30). La borne -1 permet d'isoler « 0 j »
#   dans l'intervalle ]-1, 0] ; « 30 j » (tout le mois) est gardé à part car très fréquent.
# Le khi-deux exige des variables catégorielles : sans ce découpage, l'IMC (valeurs
# 12 à 98) donnerait des dizaines de modalités, certaines presque vides.
BINS = {
    "BMI": ([0, 18.5, 25, 30, 35, 40, 200],
            ["<18,5 maigreur", "18,5-24,9 normal", "25-29,9 surpoids",
             "30-34,9 obésité I", "35-39,9 obésité II", "≥40 obésité III"]),
    "MentHlth": ([-1, 0, 5, 14, 29, 30], ["0 j", "1-5 j", "6-14 j", "15-29 j", "30 j"]),
    "PhysHlth": ([-1, 0, 5, 14, 29, 30], ["0 j", "1-5 j", "6-14 j", "15-29 j", "30 j"]),
}


# Libellés courts pour les axes des graphiques
# Les libellés complets de config.py (ex. « Études supérieures 4 ans ou plus ... »)
# sont trop longs pour l'axe horizontal d'un petit graphique ; on les remplace par
# ces versions abrégées, indexées par le code BRFSS.
SHORT = {
    "Education": {1: "Aucune", 2: "Primaire", 3: "Second. incompl.", 4: "Secondaire",
                  5: "Sup. 1-3 ans", 6: "Sup. ≥ 4 ans"},
    "Income": {1: "< 10 k$", 2: "10-15 k$", 3: "15-20 k$", 4: "20-25 k$", 5: "25-35 k$",
               6: "35-50 k$", 7: "50-75 k$", 8: "≥ 75 k$"},
}


def binned(df: pd.DataFrame, var: str) -> pd.Series:
    """Renvoie la colonne ``var``, discrétisée en classes si elle figure dans BINS.

    Paramètres
    ----------
    df  : DataFrame des données.
    var : nom de la variable.

    Renvoie
    -------
    Une Series : catégorielle (classes de BINS) pour BMI, MentHlth et PhysHlth ;
    la colonne d'origine, inchangée, pour toutes les autres variables (déjà codées).
    """
    if var in BINS:
        edges, labels = BINS[var]
        # pd.cut range chaque valeur dans un intervalle défini par « edges ».
        # right=False pour l'IMC : intervalles [a, b[ , donc 25 tombe dans « surpoids »
        # et 30 dans « obésité I », comme dans la définition OMS (IMC ≥ 25, ≥ 30...).
        # right=True pour les jours : intervalles ]a, b] , donc ]-1, 0] = exactement 0 jour.
        return pd.cut(df[var], bins=edges, labels=labels, right=False if var == "BMI" else True)
    return df[var]


def label_of(var: str, code) -> str:
    """Traduit le code numérique d'une modalité en libellé lisible.

    Paramètres
    ----------
    var  : nom de la variable (clé de ``C.DATA_DICTIONARY``).
    code : valeur codée (ex. 1 pour « Oui », 3 pour « Bonne »).

    Renvoie
    -------
    Le libellé (ex. « Oui », « 50-54 ans »). Si la variable n'a pas de table de codage
    (variable numérique) ou si le code est inconnu, renvoie simplement ``str(code)``.
    """
    cod = C.DATA_DICTIONARY[var]["codage"]
    # « codage » est un dict code -> libellé pour les variables catégorielles,
    # mais une simple phrase descriptive (str) pour les variables numériques.
    if isinstance(cod, dict):
        # int(code) : convertit un entier numpy (int16) ou un float éventuel en int Python,
        # le type des clés du dictionnaire ; un code absent renvoie le code lui-même.
        return cod.get(int(code), str(code))
    return str(code)


# --------------------------------------------------------------------------------------
# Qualité des données
# --------------------------------------------------------------------------------------
def quality_report(df: pd.DataFrame) -> dict:
    """Bilan de qualité du jeu de données : taille, manquants, doublons, déséquilibre.

    Paramètres
    ----------
    df : DataFrame complet (cible + variables).

    Renvoie
    -------
    Un dictionnaire d'indicateurs : nombre de lignes et colonnes, valeurs manquantes
    (total et par colonne), doublons (nombre et part), taux de diabète parmi les lignes
    dupliquées, effectifs de chaque classe, prévalence et ratio de déséquilibre.
    """
    n = len(df)
    # Un doublon = une ligne identique à une ligne précédente sur TOUTES les colonnes.
    # Avec 21 variables surtout binaires, deux personnes différentes peuvent avoir
    # exactement les mêmes réponses : un doublon n'est donc pas forcément une erreur.
    dup = int(df.duplicated().sum())
    # value_counts compte les 0 et les 1 de la cible ; sort_index les range dans l'ordre 0, 1.
    counts = df[C.TARGET].value_counts().sort_index()
    return dict(
        n_lignes=n, n_colonnes=df.shape[1],
        # isna().sum() compte les manquants par colonne ; le second .sum() fait le total.
        valeurs_manquantes=int(df.isna().sum().sum()),
        manquantes_par_colonne=df.isna().sum().to_dict(),
        doublons=dup, part_doublons=dup / n,
        # keep=False marque TOUS les exemplaires d'une ligne répétée (pas seulement les
        # copies). On regarde si ces profils répétés ont un taux de diabète atypique.
        taux_diabete_lignes_dupliquees=round(float(df[df.duplicated(keep=False)][C.TARGET].mean()), 4),
        n_non_diabetiques=int(counts.get(0, 0)), n_diabetiques=int(counts.get(1, 0)),
        # La cible vaut 0 ou 1 : sa moyenne est donc la proportion de 1 (prévalence).
        prevalence=float(df[C.TARGET].mean()),
        # Nombre de négatifs pour un positif (≈ 6,2 ici) ; max(..., 1) évite une division
        # par zéro si aucune ligne n'était positive.
        ratio_desequilibre=float(counts.get(0, 0) / max(counts.get(1, 1), 1)),
    )


def descriptive_stats(df: pd.DataFrame) -> pd.DataFrame:
    """Statistiques descriptives de chaque colonne, avec des intitulés en français.

    Paramètres
    ----------
    df : DataFrame des données.

    Renvoie
    -------
    Un DataFrame (une ligne par variable) : moyenne, écart-type, min, quartiles, max,
    arrondis à 2 décimales.
    """
    # describe() donne une colonne par variable ; .T (transposée) met une variable par ligne.
    # On ne garde que les statistiques utiles (on écarte « count », identique partout).
    d = df.describe().T[["mean", "std", "min", "25%", "50%", "75%", "max"]]
    d.columns = ["moyenne", "écart-type", "min", "Q1", "médiane", "Q3", "max"]
    return d.round(2)


# --------------------------------------------------------------------------------------
# Taux de diabète selon chaque variable
# --------------------------------------------------------------------------------------
def rate_by_variable(df: pd.DataFrame) -> pd.DataFrame:
    """Taux de diabète (%) et effectif pour chaque modalité de chaque variable.

    C'est l'analyse bivariée la plus parlante : par exemple, quel pourcentage de
    diabétiques parmi les personnes en « mauvaise » santé perçue, comparé aux 13,9 %
    de l'ensemble de la population ?

    Paramètres
    ----------
    df : DataFrame des données.

    Renvoie
    -------
    Une table « longue » (une ligne par couple variable × modalité) avec les colonnes
    variable, modalite (libellé lisible), code, effectif, taux_diabete (en %).
    """
    rows = []
    for var in C.FEATURES:
        # groupby regroupe les lignes par modalité (ou par classe pour les variables
        # continues). Sur la cible 0/1 : « size » = effectif, « mean » = proportion de 1.
        # observed=True : ignore les classes catégorielles vides (évite des lignes à 0).
        g = df.groupby(binned(df, var), observed=True)[C.TARGET].agg(["size", "mean"])
        # iterrows parcourt la petite table résultat : mod = modalité, r = ses valeurs.
        for mod, r in g.iterrows():
            # Variables discrétisées : la modalité est déjà un libellé (« 25-29,9 surpoids ») ;
            # sinon on traduit le code (1 -> « Oui »).
            rows.append(dict(variable=var, modalite=mod if var in BINS else label_of(var, mod),
                             code=mod, effectif=int(r["size"]),
                             taux_diabete=round(100 * r["mean"], 2)))
    # Construire la liste de dicts puis un seul DataFrame à la fin est plus simple
    # et plus rapide que d'ajouter les lignes une à une à un DataFrame.
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------------------
# Corrélations de Spearman
# --------------------------------------------------------------------------------------
# Pourquoi Spearman plutôt que Pearson ? Pearson mesure une relation LINÉAIRE entre
# deux variables quantitatives. Ici, la plupart des variables sont binaires ou ordinales
# (âge en 13 tranches, revenu en 8 classes, santé perçue de 1 à 5) : les écarts entre
# codes n'ont pas de sens métrique. Spearman travaille sur les RANGS et détecte toute
# relation monotone (qui croît ou décroît toujours), sans supposer de linéarité ni de
# normalité. ρ va de -1 (relation décroissante parfaite) à +1 (croissante parfaite).
def spearman(df: pd.DataFrame) -> pd.DataFrame:
    """Matrice des corrélations de Spearman entre la cible et toutes les variables.

    Paramètres
    ----------
    df : DataFrame des données.

    Renvoie
    -------
    Un DataFrame carré 22 × 22 (cible + 21 variables), symétrique, avec 1 sur la diagonale.
    Sert à repérer les variables redondantes entre elles (fortement corrélées).
    """
    return df[[C.TARGET] + C.FEATURES].corr(method="spearman")


def spearman_with_target(df: pd.DataFrame) -> pd.DataFrame:
    """Corrélation de Spearman de chaque variable avec la cible, avec sa p-valeur.

    Paramètres
    ----------
    df : DataFrame des données.

    Renvoie
    -------
    Un DataFrame (variable, rho, p_valeur), trié par |ρ| décroissant : les variables
    les plus liées au diabète, positivement ou négativement, apparaissent en tête.
    """
    rows = []
    for var in C.FEATURES:
        # stats.spearmanr renvoie le coefficient ρ et la p-valeur du test « ρ = 0 ».
        # Contrairement à DataFrame.corr, il fournit cette p-valeur.
        rho, p = stats.spearmanr(df[var], df[C.TARGET])
        rows.append(dict(variable=var, rho=round(rho, 4), p_valeur=p))
    out = pd.DataFrame(rows)
    # Tri par valeur absolue : un ρ = -0,15 (ex. revenu) compte autant qu'un ρ = +0,15.
    # On crée une colonne temporaire, on trie, puis on la supprime.
    out["abs_rho"] = out["rho"].abs()
    return out.sort_values("abs_rho", ascending=False).drop(columns="abs_rho").reset_index(drop=True)


# --------------------------------------------------------------------------------------
# Tests du khi-deux + V de Cramér (taille d'effet)
# --------------------------------------------------------------------------------------
def chi2_tests(df: pd.DataFrame) -> pd.DataFrame:
    """Test d'indépendance du khi-deux entre chaque variable et la cible.

    Avec ~250 000 observations, presque tout est « significatif » : on rapporte donc
    aussi le V de Cramér, qui mesure la force de l'association (0 = aucune, 1 = parfaite).
    Les variables continues sont discrétisées selon BINS.

    Paramètres
    ----------
    df : DataFrame des données.

    Renvoie
    -------
    Un DataFrame (variable, chi2, ddl, p_valeur, v_cramer, effectifs_attendus_ok), trié
    par khi-deux décroissant. ``effectifs_attendus_ok`` vaut True si tous les effectifs
    théoriques sont ≥ 5, condition usuelle de validité du test.
    """
    rows = []
    for var in C.FEATURES:
        # Tableau de contingence : lignes = modalités de la variable, colonnes = cible 0/1,
        # cellules = nombre de personnes dans chaque combinaison.
        ct = pd.crosstab(binned(df, var), df[C.TARGET])
        # H0 : la variable et le diabète sont indépendants. Le test compare les effectifs
        # observés aux effectifs « attendus » sous H0 (expected). Plus l'écart est grand,
        # plus chi2 est grand et plus p est petite. dof = degrés de liberté.
        # Remarque : pour un tableau 2 × 2, scipy applique par défaut la correction de
        # continuité de Yates, qui diminue légèrement le chi2 (effet négligeable ici).
        chi2, p, dof, expected = stats.chi2_contingency(ct)
        n = ct.values.sum()
        # V de Cramér = racine(chi2 / (n × (min(lignes, colonnes) - 1))).
        # Le chi2 grandit avec n : avec 250 000 lignes, un lien minuscule donne p ≈ 0.
        # La p-valeur dit seulement « le lien existe », pas « le lien est fort ».
        # Diviser par n neutralise la taille de l'échantillon et donne une taille d'effet
        # entre 0 et 1 (repères usuels : 0,1 faible, 0,3 moyen, 0,5 fort).
        # La cible ayant 2 colonnes, min(ct.shape) - 1 vaut ici toujours 1.
        v = np.sqrt(chi2 / (n * (min(ct.shape) - 1)))
        rows.append(dict(variable=var, chi2=round(chi2, 1), ddl=dof, p_valeur=p,
                         v_cramer=round(v, 4),
                         effectifs_attendus_ok=bool((expected >= 5).all())))
    return pd.DataFrame(rows).sort_values("chi2", ascending=False).reset_index(drop=True)


def mann_whitney(df: pd.DataFrame) -> pd.DataFrame:
    """Comparaison des distributions des variables continues entre les deux groupes.

    Le test U de Mann-Whitney est l'alternative non paramétrique au test t de Student :
    il compare les rangs des deux groupes et ne suppose pas de loi normale. C'est adapté
    ici, car MentHlth et PhysHlth sont très asymétriques (beaucoup de « 0 jour »)
    et l'IMC a une longue queue à droite.

    Paramètres
    ----------
    df : DataFrame des données.

    Renvoie
    -------
    Un DataFrame (une ligne par variable de ``C.CONTINUOUS``) : médianes et moyennes
    de chaque groupe, statistique U, p-valeur et effet rang-bisérial.
    """
    rows = []
    for var in C.CONTINUOUS:
        # a = valeurs chez les diabétiques (cible = 1), b = chez les non-diabétiques.
        a = df.loc[df[C.TARGET] == 1, var]
        b = df.loc[df[C.TARGET] == 0, var]
        # two-sided : on teste une différence dans un sens ou dans l'autre.
        u, p = stats.mannwhitneyu(a, b, alternative="two-sided")
        # Effet rang-bisérial r = 2U / (n_a × n_b) - 1, entre -1 et +1. U / (n_a × n_b) est
        # la probabilité qu'un diabétique tiré au hasard ait une valeur plus élevée qu'un
        # non-diabétique (ex aequo comptés pour moitié). r > 0 : valeurs plus élevées chez
        # les diabétiques. Comme le V de Cramér, c'est une taille d'effet, indépendante de n.
        rows.append(dict(variable=var, mediane_diabete=a.median(), mediane_non_diabete=b.median(),
                         moyenne_diabete=round(a.mean(), 2), moyenne_non_diabete=round(b.mean(), 2),
                         U=u, p_valeur=p, effet_rang_biserial=round(2 * u / (len(a) * len(b)) - 1, 4)))
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------------------
# Figures (les graphiques eux-mêmes sont dans plotting.py, réutilisables dans les notebooks)
# --------------------------------------------------------------------------------------
# Chaque fonction fig_* prépare les données, appelle une fonction tracer_* de plotting.py,
# puis save() écrit le PNG dans outputs/figures/ et renvoie son chemin.
def libelles_courts() -> dict:
    """{variable: {libellé long: libellé court}} pour raccourcir les axes des graphiques."""
    # La table des taux contient des libellés longs (via label_of) ; SHORT est indexé
    # par code. On construit donc la correspondance libellé long -> libellé court.
    return {var: {label_of(var, code): court for code, court in codes.items()}
            for var, codes in SHORT.items()}


def fig_class_balance(df: pd.DataFrame):
    """Figure 01 : effectif et pourcentage de chaque classe de la cible.

    Montre le déséquilibre (≈ 86 % / 14 %). Renvoie le chemin du PNG enregistré.
    """
    return save(tracer_repartition_cible(df[C.TARGET], figsize=(6, 3.2)), "01_repartition_cible")


def fig_rates(rates: pd.DataFrame, prevalence: float):
    """Figure 02 : grille de barres du taux de diabète par modalité, une case par variable.

    Paramètres
    ----------
    rates      : table produite par ``rate_by_variable``.
    prevalence : prévalence globale en proportion (0 à 1), tracée en tirets.

    Renvoie le chemin du PNG enregistré.
    """
    # La fonction de tracé attend la prévalence en %, d'où le facteur 100.
    fig = tracer_taux_par_modalite(rates, 100 * prevalence, variables=C.FEATURES,
                                   col_taux="taux_diabete", libelles_courts=libelles_courts())
    return save(fig, "02_taux_par_variable")


def fig_spearman(corr: pd.DataFrame):
    """Figure 03 : carte de chaleur de la matrice de Spearman (``corr``).

    Renvoie le chemin du PNG enregistré.
    """
    fig = tracer_matrice_correlation(
        corr, figsize=(9.5, 8),
        titre="Matrice des corrélations de Spearman (valeurs |ρ| ≥ 0,2 affichées)")
    return save(fig, "03_spearman_matrice")


def fig_target_assoc(sp: pd.DataFrame, chi: pd.DataFrame):
    """Figure 04 : deux panneaux côte à côte, ρ de Spearman et V de Cramér avec la cible.

    Paramètres
    ----------
    sp  : table de ``spearman_with_target``.
    chi : table de ``chi2_tests``.

    Renvoie le chemin du PNG enregistré.
    """
    # Une figure avec 2 axes (1 ligne, 2 colonnes) ; on passe chaque axe aux fonctions
    # tracer_* via ax=..., pour qu'elles dessinent dedans au lieu de créer leur figure.
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.5))
    # set_index("variable")[...] transforme la table en Series indexée par le nom de variable,
    # le format attendu par les fonctions de barres.
    tracer_correlation_cible(sp.set_index("variable")["rho"], ax=axes[0])
    # reperes=None : pas de lignes « faible / moyen » ici, le panneau est déjà chargé.
    tracer_v_cramer(chi.set_index("variable")["v_cramer"], ax=axes[1], reperes=None,
                    titre="Force d'association — V de Cramér (khi-deux)")
    fig.tight_layout()
    return save(fig, "04_association_cible")


def fig_continuous(df: pd.DataFrame):
    """Figure 05 : boîtes à moustaches des variables continues, diabétiques vs non.

    Renvoie le chemin du PNG enregistré.
    """
    fig = tracer_boites_par_groupe(
        df, C.CONTINUOUS,
        titre="Distribution des variables continues selon le statut (sans valeurs extrêmes)")
    return save(fig, "05_variables_continues")


def run_eda(df: pd.DataFrame, verbose: bool = True) -> dict:
    """Exécute toute la phase 2 et écrit tables (CSV) et figures (PNG).

    Paramètres
    ----------
    df      : DataFrame complet (cible + 21 variables).
    verbose : si True, affiche un court résumé (lignes, manquants, doublons, prévalence).

    Renvoie
    -------
    Un dictionnaire regroupant tous les résultats (qualite, taux, spearman, spearman_cible,
    khi2, mann_whitney) et la liste des chemins des figures. Appelé par ``main.py``.
    """
    C.ensure_dirs()
    # 1) Calculs : chaque fonction renvoie un dict ou un DataFrame, sans rien écrire.
    q = quality_report(df)
    rates = rate_by_variable(df)
    corr = spearman(df)
    sp = spearman_with_target(df)
    chi = chi2_tests(df)
    mw = mann_whitney(df)

    # 2) Sauvegarde des tables. index=False quand l'index n'est qu'un numéro de ligne ;
    # on le garde quand il porte une information (nom de variable en ligne).
    descriptive_stats(df).to_csv(C.TAB_DIR / "eda_statistiques_descriptives.csv")
    rates.to_csv(C.TAB_DIR / "eda_taux_par_variable.csv", index=False)
    corr.round(4).to_csv(C.TAB_DIR / "eda_spearman_matrice.csv")
    sp.to_csv(C.TAB_DIR / "eda_spearman_cible.csv", index=False)
    chi.to_csv(C.TAB_DIR / "eda_khi2.csv", index=False)
    mw.to_csv(C.TAB_DIR / "eda_mann_whitney.csv", index=False)
    # Le rapport qualité est un dict « indicateur -> valeur » : on l'écrit comme une Series
    # (une ligne par indicateur). On exclut le sous-dictionnaire des manquants par colonne,
    # qui ne tient pas dans une seule cellule.
    pd.Series({k: v for k, v in q.items() if k != "manquantes_par_colonne"}).to_csv(
        C.TAB_DIR / "eda_qualite.csv", header=["valeur"])

    # 3) Figures 01 à 05 ; chaque appel renvoie le chemin du PNG.
    figs = [fig_class_balance(df), fig_rates(rates, q["prevalence"]), fig_spearman(corr),
            fig_target_assoc(sp, chi), fig_continuous(df)]
    if verbose:
        # {:,} insère un séparateur de milliers ; {:.1f} arrondit à une décimale.
        print(f"  {q['n_lignes']:,} lignes, {q['valeurs_manquantes']} manquantes, "
              f"{q['doublons']:,} doublons ({100 * q['part_doublons']:.1f} %), "
              f"prévalence {100 * q['prevalence']:.2f} %")
    return dict(qualite=q, taux=rates, spearman=corr, spearman_cible=sp, khi2=chi,
                mann_whitney=mw, figures=figs)
