"""Style graphique commun et fonctions de graphiques réutilisables.

Les fonctions ``tracer_*`` sont génériques : elles reçoivent des données (DataFrame,
Series, matrice) et des options d'affichage, et renvoient la figure matplotlib.

- ``ax`` (optionnel) : dessiner dans un axe existant, pour composer plusieurs graphiques ;
- ``nom`` (optionnel) : enregistrer la figure dans ``outputs/figures/<nom>.png``.

Elles sont utilisées à la fois par le pipeline (``eda.py``) et par les notebooks.
Dans un notebook, écrire ``fig = tracer_...(...)`` : la figure s'affiche une seule fois.

Rôle dans le projet
-------------------
Ce module centralise l'apparence de TOUTES les figures PNG du projet : palette,
polices, grille, axes. Importer ``plotting`` suffit à appliquer ce style.

- Il ne lit ni n'écrit aucune table ; il produit uniquement des figures
  (PNG dans ``outputs/figures/`` via ``save`` ou ``nom=...``).
- Utilisé par ``eda.py`` (figures 01 à 05 de la phase 2), et pour ses constantes et
  outils (couleurs, ``style_axes``, ``save``, ``plt``) par ``modeling.py``,
  ``reduction.py`` et ``evaluation.py`` ; aussi par les notebooks
  (dont ``notebooks/01_donnees_et_analyse_exploratoire.ipynb``).
- ``main.py`` l'utilise indirectement, à travers ces modules.

Rappel Matplotlib : une **figure** (``fig``) est la feuille entière ; un **axe**
(``ax``) est un graphique à l'intérieur, avec ses axes x/y, son titre, ses barres.
Une figure peut contenir plusieurs axes (grille de sous-graphiques).
"""
from __future__ import annotations

from typing import Callable, Iterable, Mapping, Sequence

import matplotlib

# Backend « Agg » : moteur de rendu qui dessine dans une image en mémoire, sans ouvrir
# de fenêtre. Indispensable quand le pipeline tourne sans écran (serveur, terminal) :
# on ne veut que des fichiers PNG. Il doit être choisi AVANT d'importer pyplot,
# d'où l'ordre des imports (et les « noqa: E402 » qui font taire l'avertissement
# du linter sur les imports placés après du code).
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

from . import config as C  # noqa: E402

# Palette fixe du projet (codes hexadécimaux RVB). Chaque couleur garde le même sens
# dans toutes les figures : BLUE = « pas de diabète » / corrélation positive,
# ORANGE = « diabète » / élément mis en évidence / corrélation négative.
# Un lecteur qui a compris une figure retrouve ce code dans toutes les suivantes.
BLUE, ORANGE, AQUA, YELLOW = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
# SERIES : une couleur par courbe quand on compare plusieurs modèles (utilisé par
# modeling.py), toujours dans le même ordre pour qu'un modèle garde sa couleur.
SERIES = [BLUE, ORANGE, AQUA, YELLOW, "#e87ba4", "#008300", "#6250d6", "#e34948"]
# Encres : INK (presque noir) pour le texte important, INK2 (gris foncé) pour le texte
# secondaire, GRID (gris très clair) pour une grille discrète qui ne gêne pas la lecture.
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"

# rcParams = réglages par défaut de Matplotlib, valables pour toutes les figures créées
# ensuite. Les modifier une fois ici évite de répéter police, taille et couleurs dans
# chaque fonction. figure.dpi règle la résolution à l'écran ; savefig.dpi, plus élevé,
# celle des PNG enregistrés (plus nets dans le rapport).
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 10,
    "axes.titleweight": "bold", "axes.edgecolor": "#b9b8b3", "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2, "figure.dpi": 110, "savefig.dpi": 150,
    "figure.facecolor": "white", "axes.facecolor": "white",
})


# --------------------------------------------------------------------------------------
# Outils de base
# --------------------------------------------------------------------------------------
def style_axes(ax, grid="y"):
    """Applique le style épuré du projet à un axe.

    Paramètres
    ----------
    ax   : axe Matplotlib à modifier (modifié sur place, rien n'est renvoyé).
    grid : "y" (lignes horizontales), "x" (verticales), "both", ou None / "" pour
           ne pas tracer de grille.
    """
    # Les « spines » sont les 4 bordures du cadre de l'axe. On retire celles du haut et
    # de droite, qui n'apportent aucune information et alourdissent le graphique.
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    if grid:
        # Grille dans une seule direction, celle qui aide à lire les valeurs des barres.
        ax.grid(axis=grid, color=GRID, lw=0.8)
        # set_axisbelow : la grille passe DERRIÈRE les barres au lieu de les rayer.
        ax.set_axisbelow(True)


def diverging_cmap():
    """Colormap divergente orange -> gris clair -> bleu, pour les corrélations.

    Une colormap associe une couleur à chaque valeur numérique. « Divergente » signifie
    qu'elle a un centre neutre (ici gris très clair pour ρ ≈ 0) et deux extrémités de
    couleurs opposées : orange pour les valeurs négatives, bleu pour les positives.
    Ainsi le signe se lit à la teinte et l'intensité à la saturation.

    Renvoie un objet ``LinearSegmentedColormap`` (interpolation linéaire entre les 3 couleurs).
    """
    return LinearSegmentedColormap.from_list("div", [ORANGE, "#f3f2ef", BLUE])


def save(fig, name: str):
    """Enregistre la figure dans outputs/figures/<name>.png puis la ferme (usage pipeline)."""
    # Le dossier est créé s'il n'existe pas (exist_ok=True : pas d'erreur s'il existe).
    C.FIG_DIR.mkdir(parents=True, exist_ok=True)
    path = C.FIG_DIR / f"{name}.png"
    # bbox_inches="tight" rogne les marges blanches et évite de couper un titre ou
    # une légende qui dépasserait du cadre.
    fig.savefig(path, bbox_inches="tight")
    # Fermer la figure libère sa mémoire : sinon les figures du pipeline s'accumuleraient.
    plt.close(fig)
    return path


def nombre_fr(x: float, decimales: int = 0, suffixe: str = "") -> str:
    """Format français : espace pour les milliers, virgule décimale (1 234,5 %)."""
    # Le format Python « {:,.1f} » produit le style anglais « 1,234.5 ». On remplace
    # d'abord les virgules (milliers) par des espaces, puis le point décimal par une virgule.
    # L'ordre compte : dans l'autre sens, toutes les virgules deviendraient des espaces.
    return f"{x:,.{decimales}f}".replace(",", " ").replace(".", ",") + suffixe


def _figure(ax, figsize):
    """Renvoie un couple (fig, ax) prêt à dessiner.

    Si ``ax`` est None, crée une nouvelle figure de taille ``figsize`` (en pouces)
    contenant un seul axe. Sinon, réutilise l'axe fourni et retrouve sa figure parente.
    C'est ce qui permet aux fonctions tracer_* de dessiner seules OU dans une case
    d'une figure composée (comme la figure 04 de eda.py).
    Le préfixe « _ » signale une fonction interne au module.
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.figure
    return fig, ax


def _finaliser(fig, nom: str | None):
    """Enregistre la figure sous ``outputs/figures/<nom>.png`` si ``nom`` est fourni.

    Contrairement à ``save``, la figure n'est PAS fermée : elle reste disponible pour
    l'affichage dans un notebook ou pour un enregistrement ultérieur. Renvoie ``fig``.
    """
    if nom:
        C.FIG_DIR.mkdir(parents=True, exist_ok=True)
        fig.savefig(C.FIG_DIR / f"{nom}.png", bbox_inches="tight")
    return fig


# --------------------------------------------------------------------------------------
# Graphiques génériques
# --------------------------------------------------------------------------------------
# Les paramètres placés après « * » sont « keyword-only » : il faut écrire leur nom
# (ex. xlabel="..."), ce qui rend les appels lisibles et évite les erreurs d'ordre.
def tracer_barres_horizontales(
    valeurs: pd.Series, titre: str = "", *, xlabel: str = "",
    couleur: str | Sequence[str] = BLUE, surligner: Iterable | None = None,
    format_valeur: Callable[[float], str] | None = None, trier: bool = True,
    reperes: Mapping[float, str] | None = None, marge: float = 1.25,
    taille_libelles: float | None = None, ax=None, figsize=(7, 4), nom: str | None = None,
):
    """Barres horizontales étiquetées.

    valeurs       : Series (index = libellés, valeurs = longueurs des barres).
    couleur       : une couleur, ou une liste (une par barre, dans l'ordre affiché).
    surligner     : libellés à colorer en orange (ex. ["Haïti"]).
    format_valeur : fonction de formatage de l'étiquette ; None = pas d'étiquette.
    reperes       : lignes verticales pointillées, ex. {0.1: "faible", 0.3: "moyen"}.

    Autres paramètres : titre, xlabel, trier (tri croissant, donc la plus grande barre
    en haut), marge (espace à droite pour les étiquettes, en multiple de la valeur max),
    taille_libelles (police des noms de barres), ax, figsize, nom (voir l'en-tête du module).
    Renvoie la figure Matplotlib.
    """
    # barh place la première valeur en BAS : un tri croissant met donc la plus grande
    # barre en haut, ordre de lecture naturel d'un classement.
    s = valeurs.sort_values() if trier else valeurs
    fig, ax = _figure(ax, figsize)
    # On normalise « couleur » en une liste d'une couleur par barre.
    if isinstance(couleur, str):
        couleurs = [couleur] * len(s)
    else:
        couleurs = list(couleur)
    if surligner is not None:
        # set : recherche rapide ; les barres ciblées passent en orange, les autres
        # gardent leur couleur.
        cibles = set(surligner)
        couleurs = [ORANGE if lab in cibles else c for lab, c in zip(s.index, couleurs)]
    # str(i) : Matplotlib traite des libellés texte comme catégories (une barre chacun).
    ax.barh([str(i) for i in s.index], s.values, color=couleurs, height=0.65)
    # vmax sert d'échelle pour placer les étiquettes et fixer la largeur de l'axe.
    # nanmax ignore d'éventuelles valeurs manquantes ; 1.0 si la Series est vide.
    vmax = float(np.nanmax(np.abs(s.values))) if len(s) else 1.0
    if format_valeur is not None:
        # Étiquette écrite juste après le bout de chaque barre (décalage de 2 % de vmax).
        # En ordonnée, la barre n°y est à la position y (0, 1, 2...).
        for y, v in enumerate(s.values):
            ax.text(v + vmax * 0.02, y, format_valeur(v), va="center", fontsize=8, color=INK2)
        # On élargit l'axe x (marge > 1) pour que les étiquettes ne sortent pas du cadre.
        # L'axe démarre à 0 : ce cas suppose des valeurs positives.
        ax.set_xlim(0, vmax * marge)
    # Repères verticaux (ex. seuils d'interprétation du V de Cramér), avec leur nom écrit
    # sous la première barre (y = -1,2).
    for x, lab in (reperes or {}).items():
        ax.axvline(x, color=INK2, ls=":", lw=1)
        ax.text(x, -1.2, lab, fontsize=7, color=INK2, ha="center")
    # loc="left" : titre aligné à gauche, plus facile à lire qu'un titre centré.
    ax.set_title(titre, loc="left")
    if xlabel:
        ax.set_xlabel(xlabel)
    if taille_libelles:
        ax.tick_params(axis="y", labelsize=taille_libelles)
    # Barres horizontales : la grille utile est verticale (axe x).
    style_axes(ax, grid="x")
    return _finaliser(fig, nom)


def tracer_repartition_cible(
    y: pd.Series, libelles: Sequence[str] = ("Pas de diabète (0)", "Prédiabète / diabète (1)"),
    titre: str = "Répartition de la variable cible", *, ax=None, figsize=(6, 3), nom=None,
):
    """Effectif et proportion de chaque classe d'une cible binaire.

    Paramètres : y (Series de 0 et de 1), libelles (un nom par classe, dans l'ordre 0, 1),
    titre, ax, figsize, nom. Renvoie la figure Matplotlib.
    """
    # sort_index : classe 0 puis classe 1, dans l'ordre des libellés.
    effectifs = y.value_counts().sort_index()
    total = effectifs.sum()
    # On remplace l'index 0/1 par des libellés lisibles ; [: len(effectifs)] tronque
    # la liste si une classe est absente.
    s = pd.Series(effectifs.values, index=list(libelles)[: len(effectifs)])
    # Couleurs fixes : bleu = non-diabétiques, orange = diabétiques (code de tout le projet).
    # trier=False conserve l'ordre 0 puis 1. L'étiquette donne l'effectif et le pourcentage,
    # ex. « 218 334 (86,1 %) ».
    return tracer_barres_horizontales(
        s, titre, couleur=[BLUE, ORANGE][: len(s)], trier=False, marge=1.35,
        format_valeur=lambda v: f"{nombre_fr(v)} ({nombre_fr(100 * v / total, 1, ' %')})",
        ax=ax, figsize=figsize, nom=nom)


def tracer_taux_par_modalite(
    taux: pd.DataFrame, prevalence_pct: float, *, variables: Sequence[str] | None = None,
    col_taux: str = "taux_diabete_pct", col_modalite: str = "modalite",
    libelles_courts: Mapping[str, Mapping] | None = None, ncols: int = 3,
    hauteur_ligne: float = 2.4, titre: str | None = None, nom: str | None = None,
):
    """Une petite grille de barres : taux de diabète (%) pour chaque modalité de chaque variable.

    taux            : table longue avec les colonnes « variable », col_modalite, col_taux.
    prevalence_pct  : prévalence globale en %, tracée en tirets.
    libelles_courts : {variable: {modalité: libellé court}} pour raccourcir les axes.

    Autres paramètres : variables (ordre des cases ; par défaut celles de la table),
    ncols (cases par ligne), hauteur_ligne (en pouces), titre, nom.
    Renvoie la figure Matplotlib.
    """
    variables = list(variables or taux["variable"].unique())
    # Nombre de lignes de la grille, arrondi au supérieur (21 variables / 3 = 7 lignes).
    nrows = int(np.ceil(len(variables) / ncols))
    # plt.subplots crée d'un coup la figure et une grille nrows × ncols d'axes.
    # squeeze=False garantit un tableau 2D d'axes, même avec une seule ligne ou colonne.
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.3 * ncols, hauteur_ligne * nrows),
                             squeeze=False)
    # axes.flat parcourt la grille case par case ; zip s'arrête à la dernière variable.
    for ax, var in zip(axes.flat, variables):
        sub = taux[taux["variable"] == var]
        courts = (libelles_courts or {}).get(var, {})
        # courts.get(m, m) : libellé court s'il existe, sinon le libellé d'origine.
        etiquettes = [str(courts.get(m, m)) for m in sub[col_modalite]]
        # Barres verticales aux positions 0, 1, 2... ; une seule couleur, car c'est la
        # hauteur (le taux) qui porte l'information, pas la couleur.
        ax.bar(range(len(sub)), sub[col_taux], color=BLUE, width=0.7)
        # Ligne de référence : une barre au-dessus des tirets signale un groupe plus
        # touché que la moyenne de la population.
        ax.axhline(prevalence_pct, color=INK2, lw=1, ls="--")
        # Au-delà de 3 modalités, les étiquettes se chevaucheraient : on les incline à 45°
        # et on les aligne à droite pour que chaque texte finisse sous sa barre.
        rot = 45 if len(sub) > 3 else 0
        ax.set_xticks(range(len(sub)), etiquettes, rotation=rot,
                      ha="right" if rot else "center", fontsize=7)
        ax.set_title(var, loc="left", fontsize=9)
        ax.set_ylabel("% diabète", fontsize=7)
        style_axes(ax, grid="y")
    # Cases restantes de la grille (ex. 7 × 3 = 21 cases pour 21 variables : aucune) :
    # on les masque pour ne pas laisser de cadres vides.
    for ax in list(axes.flat)[len(variables):]:
        ax.axis("off")
    # tight_layout ajuste les espacements pour éviter les chevauchements ; rect réserve
    # les 3 % supérieurs de la figure au titre général (suptitle).
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    if titre is None:
        titre = ("Taux de diabète par modalité (tirets : prévalence globale "
                 f"{nombre_fr(prevalence_pct, 1, ' %')})")
    # suptitle = titre de la figure entière (au-dessus de toutes les cases), aligné à gauche.
    fig.suptitle(titre, x=0.01, y=1.0, ha="left", fontsize=12)
    return _finaliser(fig, nom)


def tracer_boites_par_groupe(
    df: pd.DataFrame, variables: Sequence[str], groupe: str = C.TARGET, *,
    libelles_groupes: Mapping = {0: "Non diabète", 1: "Diabète"},
    couleurs: Sequence[str] = (BLUE, ORANGE), titre: str | None = None, nom: str | None = None,
):
    """Boîtes à moustaches (sans valeurs extrêmes) de chaque variable selon un groupe.

    Paramètres
    ----------
    df               : DataFrame des données.
    variables        : colonnes à représenter (une case par variable, côte à côte).
    groupe           : colonne qui définit les groupes (par défaut la cible).
    libelles_groupes : {valeur du groupe: nom affiché}.
    couleurs         : une couleur par groupe, dans le même ordre.
    titre, nom       : titre général et nom du fichier PNG éventuel.

    Renvoie la figure Matplotlib.
    """
    # Une ligne de cases, une par variable ; 4 pouces de large chacune.
    fig, axes = plt.subplots(1, len(variables), figsize=(4 * len(variables), 3.4), squeeze=False)
    for ax, var in zip(axes.flat, variables):
        cles = list(libelles_groupes)
        # Une série de valeurs par groupe (ex. IMC des non-diabétiques, puis des diabétiques).
        data = [df.loc[df[groupe] == k, var] for k in cles]
        # Une boîte montre la médiane (trait), les quartiles Q1-Q3 (boîte) et l'étendue
        # hors valeurs extrêmes (moustaches). showfliers=False masque les points extrêmes :
        # avec 250 000 lignes, ils formeraient un nuage illisible.
        # patch_artist=True rend les boîtes coloriables (objets « patch » remplis).
        bp = ax.boxplot(data, tick_labels=[libelles_groupes[k] for k in cles], patch_artist=True,
                        showfliers=False, widths=0.5, medianprops=dict(color=INK))
        # boxplot renvoie un dict d'éléments graphiques ; on colore chaque boîte
        # avec la couleur de son groupe (alpha = légère transparence).
        for patch, col in zip(bp["boxes"], couleurs):
            patch.set_facecolor(col)
            patch.set_alpha(0.85)
        ax.set_title(var, loc="left")
        style_axes(ax, grid="y")
    if titre:
        fig.suptitle(titre, x=0.01, y=1.02, ha="left", fontsize=11)
    fig.tight_layout()
    return _finaliser(fig, nom)


def tracer_matrice_correlation(
    corr: pd.DataFrame, *, seuil: float = 0.2, titre: str | None = None,
    label_barre: str = "ρ de Spearman", ax=None, figsize=(10, 8.5), nom: str | None = None,
):
    """Carte de chaleur d'une matrice de corrélation ; les valeurs |ρ| ≥ seuil sont écrites.

    Paramètres : corr (matrice carrée, index = colonnes), seuil, titre, label_barre
    (titre de la barre de couleurs), ax, figsize, nom. Renvoie la figure Matplotlib.
    """
    fig, ax = _figure(ax, figsize)
    # imshow affiche la matrice comme une image : une case colorée par coefficient.
    # vmin=-1 et vmax=1 fixent l'échelle : 0 tombe exactement au centre neutre de la
    # colormap divergente, et les couleurs restent comparables d'une figure à l'autre.
    im = ax.imshow(corr.values, cmap=diverging_cmap(), vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr.columns)), corr.columns, rotation=90, fontsize=7)
    ax.set_yticks(range(len(corr.index)), corr.index, fontsize=7)
    # On n'écrit que les coefficients notables (|ρ| ≥ seuil), hors diagonale (toujours 1) :
    # écrire les 484 valeurs rendrait la carte illisible.
    for i in range(corr.shape[0]):
        for j in range(corr.shape[1]):
            v = corr.values[i, j]
            if abs(v) >= seuil and i != j:
                # Texte blanc sur les cases foncées (|ρ| > 0,55), noir sinon, pour le contraste.
                # Attention : en coordonnées d'image, x = colonne (j) et y = ligne (i).
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=6,
                        color="white" if abs(v) > 0.55 else INK)
    # Barre de couleurs (légende de l'échelle) ; shrink la raccourcit à 75 % de la hauteur.
    fig.colorbar(im, ax=ax, shrink=0.75, label=label_barre)
    if titre is None:
        titre = f"Corrélations de Spearman (|ρ| ≥ {nombre_fr(seuil, 1)} affichées)"
    ax.set_title(titre, loc="left")
    fig.tight_layout()
    return _finaliser(fig, nom)


def tracer_correlation_cible(
    rho: pd.Series, titre: str = "Corrélation de Spearman avec la cible", *,
    ax=None, figsize=(6, 5.5), nom: str | None = None,
):
    """Barres divergentes : bleu pour une corrélation positive, orange pour une négative.

    Paramètres : rho (Series index = variable, valeur = ρ), titre, ax, figsize, nom.
    Renvoie la figure Matplotlib.
    """
    # Tri par |ρ| croissant (la plus forte corrélation finit en haut), mais on garde le
    # signe : reindex réordonne la Series d'origine selon l'ordre des valeurs absolues.
    s = rho.reindex(rho.abs().sort_values().index)
    fig, ax = _figure(ax, figsize)
    # Mêmes conventions que la colormap divergente : bleu = positif, orange = négatif.
    ax.barh(s.index, s.values, color=[BLUE if r >= 0 else ORANGE for r in s.values], height=0.65)
    # Axe vertical en 0 : les barres partent vers la droite (positif) ou la gauche (négatif).
    ax.axvline(0, color=INK2, lw=0.8)
    ax.set_title(titre, loc="left")
    ax.set_xlabel("ρ (bleu : positive, orange : négative)")
    ax.tick_params(axis="y", labelsize=8)
    style_axes(ax, grid="x")
    return _finaliser(fig, nom)


def tracer_v_cramer(
    v: pd.Series, titre: str = "Force de l'association avec le diabète", *,
    reperes: Mapping[float, str] | None = {0.1: "faible", 0.3: "moyen"},
    ax=None, figsize=(7, 5.5), nom: str | None = None,
):
    """V de Cramér par variable, avec les repères usuels de force d'association.

    Paramètres : v (Series index = variable, valeur = V de Cramér), titre, reperes
    (seuils tracés en pointillés ; None pour n'en tracer aucun), ax, figsize, nom.
    Renvoie la figure Matplotlib.
    """
    # Simple spécialisation de tracer_barres_horizontales (barres triées, bleues).
    # Les repères 0,1 et 0,3 sont les seuils usuels « faible » et « moyen » (Cohen).
    return tracer_barres_horizontales(v, titre, xlabel="V de Cramér", reperes=reperes,
                                      taille_libelles=8, ax=ax, figsize=figsize, nom=nom)
