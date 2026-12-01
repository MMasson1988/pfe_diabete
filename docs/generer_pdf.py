"""
Génère les deux PDF du projet à partir des résultats du pipeline :
  - docs/PAS_Diabete_silencieux.pdf         (Plan d'Action et de Suivi du PFE)
  - docs/Documentation_technique.pdf        (documentation du code et des résultats)

Usage : python docs/generer_pdf.py     (après python main.py)

Le PDF est construit avec ReportLab, et plus précisément sa couche « platypus » (PLATYPUS =
Page Layout and Typography Using Scripts). Principe : on ne dessine pas page par page ; on
remplit une liste Python appelée « story » avec des blocs (Paragraph, Table, Image, Spacer,
PageBreak…), puis SimpleDocTemplate.build(story) les répartit automatiquement sur les pages.
Les chiffres et figures viennent des fichiers écrits par main.py (outputs/ et models/).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (Image, KeepTogether, PageBreak, Paragraph, Preformatted,
                                SimpleDocTemplate, Spacer, Table, TableStyle)

# Racine du projet ajoutée à sys.path pour importer le paquet diabete/ (paramètres, libellés)
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from diabete import config as C  # noqa: E402
from diabete.modeling import MODELS, STRATEGIES  # noqa: E402

DOCS = ROOT / "docs"
FIG, TAB, OUT, MOD = C.FIG_DIR, C.TAB_DIR, C.OUT_DIR, C.MODEL_DIR

# ----------------------------------------------------------------------------- polices
# Les polices standard du PDF (Helvetica…) ne contiennent pas tous les symboles utilisés
# (≥, ρ, χ², ①…). On enregistre donc des polices TrueType DejaVu sous des noms courts
# (DV, DV-B, DV-I, DV-M), puis on déclare la famille « DV » pour que <b> et <i> dans un
# Paragraph basculent automatiquement vers la version grasse ou italique.
# Attention : le dossier ci-dessous est un chemin Linux ; ailleurs l'enregistrement échoue.
FONT_DIR = Path("/usr/share/fonts/truetype/dejavu")
for name, f in [("DV", "DejaVuSans.ttf"), ("DV-B", "DejaVuSans-Bold.ttf"),
                ("DV-I", "DejaVuSans-Oblique.ttf"), ("DV-M", "DejaVuSansMono.ttf")]:
    try:
        pdfmetrics.registerFont(TTFont(name, str(FONT_DIR / f)))
    except Exception:  # repli : polices standard (accents OK, symboles grecs non)
        pass
pdfmetrics.registerFontFamily("DV", normal="DV", bold="DV-B", italic="DV-I", boldItalic="DV-B")

# Palette commune aux deux documents (mêmes couleurs que les figures du projet)
BLUE = colors.HexColor("#2a78d6")
NAVY = colors.HexColor("#173f6e")
ORANGE = colors.HexColor("#eb6834")
LIGHT = colors.HexColor("#eef4fb")
GRAYL = colors.HexColor("#f3f2ef")
INK2 = colors.HexColor("#52514e")

# Styles de paragraphe : un ParagraphStyle fixe police, taille (fontSize), interligne
# (leading), couleur, alignement et espacements. On les range dans un dictionnaire S pour les
# appeler par un nom court (S["h1"], S["body"]…). keepWithNext=1 empêche un titre de rester
# seul en bas de page. getSampleStyleSheet() fournit les styles par défaut de ReportLab
# (non utilisés ensuite ici).
ss = getSampleStyleSheet()
S = {
    "title": ParagraphStyle("t", fontName="DV-B", fontSize=22, leading=27, textColor=NAVY,
                            alignment=TA_CENTER, spaceAfter=10),
    "subtitle": ParagraphStyle("st", fontName="DV", fontSize=13, leading=17, textColor=INK2,
                               alignment=TA_CENTER, spaceAfter=6),
    "h1": ParagraphStyle("h1", fontName="DV-B", fontSize=15, leading=19, textColor=NAVY,
                         spaceBefore=12, spaceAfter=8, keepWithNext=1),
    "h2": ParagraphStyle("h2", fontName="DV-B", fontSize=11.5, leading=15, textColor=BLUE,
                         spaceBefore=9, spaceAfter=5, keepWithNext=1),
    "body": ParagraphStyle("b", fontName="DV", fontSize=9.5, leading=13.5, spaceAfter=5),
    "small": ParagraphStyle("s", fontName="DV", fontSize=8, leading=10.5),
    "smallb": ParagraphStyle("sb", fontName="DV-B", fontSize=8, leading=10.5, textColor=colors.white),
    "bullet": ParagraphStyle("bu", fontName="DV", fontSize=9.5, leading=13.5, leftIndent=14,
                             bulletIndent=4, spaceAfter=2),
    "caption": ParagraphStyle("c", fontName="DV-I", fontSize=8, leading=10, textColor=INK2,
                              alignment=TA_CENTER, spaceAfter=8),
    "code": ParagraphStyle("code", fontName="DV-M", fontSize=7.8, leading=10, backColor=GRAYL,
                           borderPadding=6, leftIndent=4, rightIndent=4, spaceBefore=3,
                           spaceAfter=8),
    "box": ParagraphStyle("box", fontName="DV", fontSize=9, leading=12.5, backColor=LIGHT,
                          borderColor=BLUE, borderWidth=0.6, borderPadding=7, spaceBefore=5,
                          spaceAfter=10),
}


# ----------------------------------------------------------------------------- briques
def P(t, s="body"):
    """Crée un paragraphe avec le style nommé s.

    Le texte accepte un mini-HTML propre à ReportLab : <b>, <i>, <br/>, <font name=...>,
    <super>. Un « & » littéral doit donc s'écrire &amp;.
    """
    return Paragraph(t, S[s])


def bullets(items, s="bullet"):
    """Transforme une liste de chaînes en liste de paragraphes à puce (à ajouter à la story)."""
    return [Paragraph(i, S[s], bulletText="•") for i in items]


def code(t):
    """Bloc de code en police à chasse fixe (Preformatted garde espaces et retours à la ligne)."""
    return Preformatted(t.strip("\n"), S["code"])


def table(data, widths, header=True, zebra=True, font=7.8, align_left=True):
    """Construit un tableau mis en forme à partir d'une liste de lignes.

    data : liste de lignes (la première est l'en-tête si header=True) ; widths : largeur de
    chaque colonne ; zebra : une ligne sur deux grisée ; font : taille du texte des cellules.
    Le paramètre align_left n'est pas utilisé dans le corps de la fonction.
    """
    # Chaque chaîne devient un Paragraph : c'est ce qui permet le retour à la ligne automatique
    # dans une cellule (une simple chaîne resterait sur une seule ligne et déborderait).
    rows = []
    for i, r in enumerate(data):
        st = S["smallb"] if (header and i == 0) else ParagraphStyle(
            "cell", parent=S["small"], fontSize=font, leading=font * 1.3)
        rows.append([c if not isinstance(c, str) else Paragraph(c, st) for c in r])
    # repeatRows=1 : l'en-tête est répété en haut de chaque page si le tableau est coupé.
    t = Table(rows, colWidths=widths, repeatRows=1 if header else 0)
    # TableStyle : liste de commandes (NOM, (col, ligne) de début, (col, ligne) de fin, valeur).
    # Les indices négatifs comptent depuis la fin : (-1, -1) = dernière cellule.
    style = [("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
             ("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#c9c8c3")),
             ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
             ("LEFTPADDING", (0, 0), (-1, -1), 4), ("RIGHTPADDING", (0, 0), (-1, -1), 4)]
    if header:
        style.append(("BACKGROUND", (0, 0), (-1, 0), NAVY))
    if zebra:
        for i in range(1 if header else 0, len(rows)):
            if i % 2 == 0:
                style.append(("BACKGROUND", (0, i), (-1, i), GRAYL))
    t.setStyle(TableStyle(style))
    return t


def figure(path: Path, width, caption=None):
    """Insère une image PNG à la largeur voulue, avec une légende facultative.

    La hauteur est calculée pour garder les proportions de l'image. KeepTogether évite que
    l'image et sa légende soient séparées par un saut de page. Si la figure n'existe pas
    encore, un message remplace l'image au lieu de faire échouer la génération.
    """
    if not path.exists():
        return [P(f"<i>[Figure absente : {path.name} — lancez python main.py]</i>")]
    from reportlab.lib.utils import ImageReader
    iw, ih = ImageReader(str(path)).getSize()
    img = Image(str(path), width=width, height=width * ih / iw)
    out = [img]
    if caption:
        out.append(P(caption, "caption"))
    return [KeepTogether(out)]


def footer(title):
    """Renvoie une fonction qui dessine le pied de page et le filet du haut de chaque page.

    ReportLab appelle cette fonction après la mise en page de chaque page ; elle dessine
    directement sur le « canvas » (couche bas niveau), en coordonnées mesurées depuis le coin
    inférieur gauche de la page. La fermeture (fonction dans une fonction) permet de
    mémoriser le titre du document.
    """
    def _f(canvas, doc):
        # saveState / restoreState : on modifie police et couleurs sans perturber la suite
        canvas.saveState()
        canvas.setFont("DV", 7.5)
        canvas.setFillColor(INK2)
        w, h = doc.pagesize
        canvas.drawString(1.8 * cm, 1.1 * cm, f"{title} — Moise Masson — L3 IA & Data Mining, ESIH / UMP")
        canvas.drawRightString(w - 1.8 * cm, 1.1 * cm, f"Page {doc.page}")
        canvas.setStrokeColor(BLUE)
        canvas.setLineWidth(0.6)
        canvas.line(1.8 * cm, h - 1.2 * cm, w - 1.8 * cm, h - 1.2 * cm)
        canvas.restoreState()
    return _f


def cover(title, subtitle, extra):
    """Construit la page de garde : titres centrés, tableau d'informations, saut de page.

    extra : lignes supplémentaires [libellé, valeur] ajoutées au tableau (version, suivi…).
    Renvoie une liste de blocs platypus qui sert de début de story.
    """
    story = [Spacer(1, 3.2 * cm),
             P("Licence 3 — Intelligence Artificielle &amp; Data Mining", "subtitle"),
             P("École Supérieure d'Infotronique d'Haïti (ESIH) — Université Mohammed Premier (UMP), Oujda",
               "subtitle"),
             Spacer(1, 1.6 * cm), P(title, "title"), P(subtitle, "subtitle"), Spacer(1, 1.8 * cm)]
    info = [["Étudiant", "Moise Masson"], ["Encadrant", "Abdelaadim Khriss"],
            ["Sujet", "Diabète silencieux : démasquer la maladie en 10 questions (apprentissage sur données tabulaires)"],
            ["Période", "12 octobre – 11 décembre 2026 (9 semaines)"]] + extra
    story.append(table(info, [4 * cm, 11 * cm], header=False, font=9.5))
    story.append(PageBreak())
    return story


# =========================================================================================
# 1) PAS — Plan d'Action et de Suivi
# =========================================================================================
WEEKS = ["S1\n12-18 oct", "S2\n19-25 oct", "S3\n26 oct-1 nov", "S4\n2-8 nov", "S5\n9-15 nov",
         "S6\n16-22 nov", "S7\n23-29 nov", "S8\n30 nov-6 déc", "S9\n7-11 déc"]
PHASES = [
    # (phase, intitulé, semaines actives (1-9), livrable)
    ("0", "Cadrage du sujet et plan de travail", [1, 2], "Sujet validé, PAS"),
    ("1", "Données et dictionnaire des données", [2, 3], "CSV + dictionnaire"),
    ("2", "Analyse exploratoire", [3, 4], "Notebook EDA"),
    ("3", "Prétraitement et rééquilibrage", [4], "Pipelines imblearn"),
    ("4", "Modélisation (LR, RF, LightGBM)", [4, 5], "Tableau comparatif"),
    ("5", "Réduction du questionnaire", [5, 6], "Courbe + ~10 questions"),
    ("6", "Seuil et évaluation finale", [6, 7], "Matrice de confusion test"),
    ("7", "Application Streamlit en ligne", [7, 8], "URL publique"),
    ("8", "Rédaction du mémoire (30-40 p.)", [2, 3, 4, 5, 6, 7, 8, 9], "Mémoire déposé"),
    ("—", "Soutenance (diapositives, démo)", [9], "Présentation"),
]


def gantt():
    """Diagramme de Gantt sous forme de tableau : une ligne par phase, une colonne par semaine.

    Les cellules des semaines actives sont simplement colorées (bleu pour les phases
    techniques, orange pour la rédaction du mémoire).
    """
    head = ["Ph.", "Activité"] + WEEKS + ["Livrable"]
    rows = [head]
    for ph, lab, wks, liv in PHASES:
        rows.append([ph, lab] + [""] * 9 + [liv])
    w = [1.1 * cm, 5.4 * cm] + [1.85 * cm] * 9 + [3.6 * cm]
    data = []
    for i, r in enumerate(rows):
        st = S["smallb"] if i == 0 else S["small"]
        data.append([Paragraph(str(c).replace("\n", "<br/>"), st) for c in r])
    t = Table(data, colWidths=w, repeatRows=1)
    style = [("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#c9c8c3")),
             ("BACKGROUND", (0, 0), (-1, 0), NAVY), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
             ("TOPPADDING", (0, 0), (-1, -1), 4), ("BOTTOMPADDING", (0, 0), (-1, -1), 4)]
    # Ligne i = phase i (la ligne 0 est l'en-tête). Semaine wk -> colonne 1 + wk, car les
    # colonnes 0 et 1 sont « Ph. » et « Activité » (S1 est donc en colonne 2).
    for i, (ph, _, wks, _) in enumerate(PHASES, 1):
        col = ORANGE if ph in ("8",) else BLUE
        for wk in wks:
            style.append(("BACKGROUND", (1 + wk, i), (1 + wk, i), col))
    # jalon : semaine en cours (S3, envoi du notebook)
    style.append(("BOX", (4, 0), (4, -1), 1.4, colors.HexColor("#e34948")))
    t.setStyle(TableStyle(style))
    return t


def build_pas():
    """Génère docs/PAS_Diabete_silencieux.pdf (A4 paysage) et renvoie son chemin.

    Le contenu est fixe (objectifs, Gantt, plan d'action, jalons, risques) : il ne dépend
    pas des résultats du pipeline.
    """
    out = DOCS / "PAS_Diabete_silencieux.pdf"
    # SimpleDocTemplate : gabarit d'une colonne de texte entre les marges ; landscape(A4)
    # inverse largeur et hauteur de la page A4.
    doc = SimpleDocTemplate(str(out), pagesize=landscape(A4), leftMargin=1.6 * cm,
                            rightMargin=1.6 * cm, topMargin=1.6 * cm, bottomMargin=1.6 * cm,
                            title="PAS — Diabète silencieux", author="Moise Masson")
    # st est la « story » : la liste des blocs, complétée section par section avec += et append
    st = cover("Plan d'Action et de Suivi (PAS)",
               "Projet de fin d'études — Diabète silencieux : démasquer la maladie en 10 questions",
               [["Version", "1.0 — 25 octobre 2026"],
                ["Suivi", "Séance d'encadrement hebdomadaire ; envoi de l'avancement avant chaque séance"]])

    st += [P("1. Objectifs du projet", "h1"),
           P("<b>Objectif général.</b> Concevoir un outil de dépistage qui estime, à partir d'une "
             "dizaine de questions simples, le risque qu'une personne soit diabétique ou prédiabétique "
             "sans le savoir, et le mettre en ligne gratuitement."),
           P("<b>Objectifs spécifiques.</b>")]
    st += bullets([
        "OS1 — Constituer un jeu de données documenté (BRFSS 2015, fichier binaire non équilibré) et son dictionnaire.",
        "OS2 — Décrire les facteurs associés au diabète (taux par variable, Spearman, khi-deux).",
        "OS3 — Comparer trois stratégies de rééquilibrage et trois modèles en validation croisée stratifiée, sans fuite de données.",
        "OS4 — Réduire le questionnaire à une dizaine de questions en limitant la perte d'AUC PR (≤ 0,01).",
        "OS5 — Choisir un seuil qui favorise le rappel (cible : rappel ≥ 0,80) et évaluer une seule fois sur le jeu de test.",
        "OS6 — Déployer un questionnaire Streamlit public, à coût nul.",
        "OS7 — Rédiger un mémoire de 30 à 40 pages et préparer la soutenance.",
    ])
    st += [Spacer(1, 4), P("2. Chronogramme (diagramme de Gantt)", "h1"), gantt(),
           Spacer(1, 6),
           P("Bleu : phases techniques · Orange : rédaction du mémoire, menée en continu · "
             "Cadre rouge : semaine S3, envoi du notebook d'analyse exploratoire à l'encadrant.", "small"),
           PageBreak()]

    st += [P("3. Plan d'action détaillé", "h1")]
    detail = [
        ["Phase", "Tâches", "Livrables", "Semaine", "Indicateur de réussite"],
        ["1. Données",
         "Télécharger le CSV binaire non équilibré (Kaggle alexteboul) ; écarter le fichier 5050split de "
         "l'évaluation ; vérifier le schéma (22 colonnes) ; rédiger le dictionnaire : signification et "
         "codage de chaque variable (Age, GenHlth, Income, Education sont des codes).",
         "data/ ; dictionnaire_donnees.csv ; section 1 du notebook", "S2-S3",
         "253 680 lignes chargées ; 22 variables documentées"],
        ["2. Analyse exploratoire",
         "Valeurs manquantes, doublons, proportion de chaque classe ; taux de diabète par modalité ; "
         "corrélations de Spearman ; tests du khi-deux et V de Cramér ; Mann-Whitney pour l'IMC et les jours "
         "de mauvaise santé.",
         "Notebook 01 (exécuté) ; 5 figures ; tables CSV", "S3-S4",
         "Notebook envoyé à l'encadrant avant la séance de S4"],
        ["3. Prétraitement et rééquilibrage",
         "Séparation stratifiée 80/20 (stratify=y, graine 42) ; Pipeline imbalanced-learn ; comparer "
         "pondération des classes, sous-échantillonnage aléatoire et SMOTE, appliqués seulement aux plis "
         "d'entraînement.",
         "diabete/modeling.py", "S4", "Aucune opération de rééquilibrage hors Pipeline"],
        ["4. Modélisation",
         "Régression logistique, forêt aléatoire, LightGBM × 4 stratégies (dont référence sans "
         "rééquilibrage) en validation croisée stratifiée à 5 plis. Métriques : rappel, précision, F1, "
         "AUC ROC et surtout AUC PR.",
         "comparaison_modeles.csv ; figure 6", "S4-S5", "12 configurations évaluées ; modèle retenu justifié"],
        ["5. Réduction du questionnaire",
         "Importance par permutation et SHAP ; retrait des variables une à une ; courbe « nombre de "
         "questions / performance » ; choix d'une dizaine de questions simples.",
         "importance_variables.csv ; courbe ; liste des questions", "S5-S6",
         "Perte d'AUC PR ≤ 0,01 par rapport au modèle complet"],
        ["6. Seuil et évaluation finale",
         "Seuil choisi sur la courbe précision/rappel des prédictions hors-pli (entraînement) pour un rappel "
         "≥ 0,80 ; évaluation unique sur le test : matrice de confusion, rappel, précision.",
         "evaluation_test.csv ; modèle .joblib", "S6-S7", "Test évalué une seule fois (fichier verrou)"],
        ["7. Application",
         "Questionnaire Streamlit qui affiche un score de risque ; dépôt GitHub ; déploiement gratuit sur "
         "Streamlit Community Cloud (alternative : Hugging Face Spaces).",
         "URL publique ; app/streamlit_app.py", "S7-S8", "Application accessible depuis un téléphone"],
        ["8. Mémoire",
         "Rédaction en parallèle (voir § 5) ; relecture ; mise en page ; bibliographie.",
         "Mémoire PDF 30-40 p.", "S2-S9", "Dépôt le 11 décembre 2026"],
    ]
    st.append(table(detail, [3 * cm, 10.2 * cm, 5.2 * cm, 1.7 * cm, 5.6 * cm], font=7.8))
    st.append(PageBreak())

    st += [P("4. Jalons et suivi avec l'encadrant", "h1")]
    jalons = [
        ["Date (fin de semaine)", "Jalon", "À transmettre à l'encadrant"],
        ["25 oct (S2)", "Plan de travail reçu ; PAS établi ; données chargées", "PAS (ce document)"],
        ["1 nov (S3)", "Analyse exploratoire, même partielle", "Notebook 01 (.ipynb + .html)"],
        ["8 nov (S4)", "Pipelines de rééquilibrage opérationnels", "Code + premiers scores de validation croisée"],
        ["15 nov (S5)", "Comparaison des modèles terminée", "Tableau comparatif, modèle retenu"],
        ["22 nov (S6)", "Questionnaire réduit", "Courbe questions / performance, liste des questions"],
        ["29 nov (S7)", "Seuil + évaluation finale ; prototype d'application", "Matrice de confusion, lien de test"],
        ["6 déc (S8)", "Application en ligne ; mémoire complet en version 1", "URL publique, mémoire v1"],
        ["11 déc (S9)", "Dépôt du mémoire final ; soutenance", "Mémoire final, diapositives"],
    ]
    st.append(table(jalons, [4 * cm, 10 * cm, 11.5 * cm], font=8.5))
    st += [Spacer(1, 6), P("<b>Organisation du suivi.</b> Une séance d'encadrement a lieu chaque semaine. "
                           "Avant chaque séance, l'état d'avancement (notebook, figures, points bloquants, "
                           "questions) est envoyé par courriel. Les remarques de l'encadrant sont reportées "
                           "dans un journal de bord et intégrées la semaine suivante.")]

    st += [P("5. Plan prévisionnel du mémoire (30 à 40 pages)", "h1")]
    plan = [
        ["Partie", "Contenu", "Pages", "Rédigé en"],
        ["Introduction", "Contexte (diabète non diagnostiqué), problématique, objectifs, plan", "2-3", "S2-S3"],
        ["Ch. 1 — État de l'art", "Diabète et dépistage (scores FINDRISC, ADA) ; apprentissage sur données "
         "déséquilibrées ; métriques ; travaux sur BRFSS", "6-8", "S3-S5"],
        ["Ch. 2 — Données et analyse exploratoire", "BRFSS 2015, dictionnaire, qualité, résultats de l'EDA", "6-7", "S3-S4"],
        ["Ch. 3 — Méthodologie", "Découpage, Pipeline imblearn, validation croisée, modèles, SHAP, "
         "élimination récursive, choix du seuil", "5-6", "S4-S6"],
        ["Ch. 4 — Résultats", "Comparaison, questionnaire réduit, évaluation sur le test, discussion", "6-8", "S6-S7"],
        ["Ch. 5 — Application", "Architecture, interface, déploiement gratuit, tests", "3-4", "S7-S8"],
        ["Conclusion", "Bilan, limites (auto-déclaration, population américaine 2015), perspectives "
         "(adaptation au contexte haïtien)", "2", "S8"],
        ["Annexes", "Dictionnaire complet, code, captures de l'application", "—", "S9"],
    ]
    st.append(table(plan, [5 * cm, 14 * cm, 2.2 * cm, 2.6 * cm], font=8.3))
    st.append(PageBreak())

    st += [P("6. Risques et mesures d'atténuation", "h1")]
    risques = [
        ["Risque", "Probabilité", "Impact", "Mesure"],
        ["Fuite de données (rééquilibrage ou sélection faits sur tout le jeu)", "Moyenne", "Élevé",
         "Rééquilibrage dans le Pipeline ; test isolé dès le début ; sélection et seuil sur l'entraînement uniquement"],
        ["Réutilisation du jeu de test pour ajuster le modèle", "Moyenne", "Élevé",
         "Évaluation unique, bloquée par un fichier verrou"],
        ["Temps de calcul (forêt aléatoire + SMOTE sur 200 000 lignes)", "Moyenne", "Moyen",
         "Mode échantillon pour le développement ; LightGBM pour l'élimination récursive"],
        ["Performance modeste (associations univariées faibles)", "Élevée", "Moyen",
         "Objectif fixé sur le rappel ; comparaison au hasard (AUC PR = prévalence) ; discussion honnête"],
        ["Incompatibilité de versions au déploiement (modèle .joblib)", "Moyenne", "Moyen",
         "Versions figées dans app/requirements.txt et enregistrées dans metadata.json"],
        ["Retard sur la rédaction", "Moyenne", "Élevé", "Rédaction en continu dès S2 ; 1 chapitre par jalon"],
        ["Mise en veille de l'application gratuite", "Élevée", "Faible",
         "Prévenir le jury ; ouvrir l'URL avant la soutenance ; capture vidéo de secours"],
    ]
    st.append(table(risques, [7.2 * cm, 2.3 * cm, 2 * cm, 14 * cm], font=8.3))
    st += [P("7. Ressources (toutes gratuites)", "h1")]
    st += bullets([
        "Données : CDC Diabetes Health Indicators (Kaggle, alexteboul ; documentation UCI n° 891).",
        "Langage et bibliothèques : Python 3, pandas, SciPy, scikit-learn, imbalanced-learn, LightGBM, SHAP, matplotlib, Jupyter.",
        "Application : Streamlit ; hébergement Streamlit Community Cloud ou Hugging Face Spaces ; code sur GitHub.",
        "Rédaction : Word ou LaTeX (Overleaf) ; gestion bibliographique Zotero.",
    ])
    # build() découpe la story en pages ; la page de garde n'a pas de pied de page
    # (fonction qui ne fait rien), les suivantes reçoivent le pied de page « PAS ».
    doc.build(st, onFirstPage=lambda c, d: None, onLaterPages=footer("PAS"))
    return out


# =========================================================================================
# 2) Documentation technique
# =========================================================================================
def fmt(x, d=3):
    """Formate un nombre avec d décimales et une virgule décimale (usage français)."""
    return f"{x:.{d}f}".replace(".", ",")


def pct(x, d=1):
    """Formate une proportion (0,139) en pourcentage français (« 13,9 % »)."""
    return f"{100 * x:.{d}f} %".replace(".", ",")


def load_results():
    """Lit les tables CSV et fichiers JSON produits par main.py.

    Renvoie un dictionnaire nom -> DataFrame ou dict ; la valeur est None si le fichier
    n'existe pas encore, ce qui permet de générer un document partiel.
    """
    r = {}
    for name in ["eda_qualite", "comparaison_modeles", "importance_variables",
                 "courbe_questions_performance", "evaluation_test", "eda_khi2", "eda_spearman_cible"]:
        p = TAB / f"{name}.csv"
        r[name] = pd.read_csv(p) if p.exists() else None
    for name, p in [("best", OUT / "meilleure_config.json"), ("sel", OUT / "selection_questions.json"),
                    ("meta", MOD / "metadata.json")]:
        r[name] = json.loads(p.read_text(encoding="utf-8")) if p.exists() else None
    return r


def build_doc():
    """Génère docs/Documentation_technique.pdf (A4 portrait) et renvoie son chemin.

    Les tableaux et chiffres sont lus dans les résultats du pipeline (load_results) ; chaque
    section dont les fichiers manquent est simplement omise ou remplacée par un message.
    """
    R = load_results()
    out = DOCS / "Documentation_technique.pdf"
    doc = SimpleDocTemplate(str(out), pagesize=A4, leftMargin=1.8 * cm, rightMargin=1.8 * cm,
                            topMargin=1.7 * cm, bottomMargin=1.7 * cm,
                            title="Documentation technique — Diabète silencieux", author="Moise Masson")
    # Largeur utile du texte = largeur A4 moins les deux marges de 1,8 cm ; elle sert à
    # dimensionner tableaux et figures (ReportLab mesure en points : 1 cm ≈ 28,35 pt).
    W = A4[0] - 3.6 * cm
    meta, best, sel = R["meta"], R["best"], R["sel"]
    st = cover("Documentation technique",
               "Code Python, méthodologie, résultats et procédure de déploiement gratuit",
               [["Version", f"1.0 — {meta['date'][:10] if meta else '2026-10-25'}"],
                ["Code", "Dossier pfe_diabete/ (main.py, paquet diabete/, notebook, application)"]])

    # ---- sommaire
    st += [P("Sommaire", "h1")]
    st += bullets(["1. Vue d'ensemble", "2. Installation et exécution", "3. Phase 1 — Données et dictionnaire",
                   "4. Phase 2 — Analyse exploratoire", "5. Phases 3 et 4 — Rééquilibrage et modélisation",
                   "6. Phase 5 — Réduction du questionnaire", "7. Phase 6 — Seuil et évaluation finale",
                   "8. Phase 7 — Application Streamlit et déploiement gratuit",
                   "9. Limites et pistes d'amélioration", "10. Références"])

    # ---- 1
    st += [P("1. Vue d'ensemble", "h1"),
           P("Le projet suit les huit phases fixées par l'encadrant. Chaque phase correspond à un module du "
             "paquet <font name='DV-M'>diabete/</font> et peut être relancée séparément grâce à "
             "<font name='DV-M'>main.py</font>. Les résultats (tables CSV, figures PNG, modèle) sont écrits "
             "dans <font name='DV-M'>outputs/</font> et <font name='DV-M'>models/</font> ; ce document est "
             "régénéré automatiquement à partir d'eux."),
           P("<b>Règle centrale : aucune fuite d'information depuis le jeu de test.</b> Le test (20 %) est mis "
             "de côté dès le chargement. Le rééquilibrage, le choix du modèle, la sélection des questions et le "
             "choix du seuil sont faits uniquement sur l'entraînement, par validation croisée. Le test n'est "
             "utilisé qu'une fois, en phase 6.", "box")]
    flow = [["Étape", "Module", "Données utilisées", "Sortie principale"],
            ["1. Données", "data.py", "Tout le fichier", "dictionnaire_donnees.csv"],
            ["2. Exploration", "eda.py", "Tout le fichier (description)", "figures 01-05, tables eda_*"],
            ["3-4. Modélisation", "modeling.py", "Entraînement, CV 5 plis", "comparaison_modeles.csv"],
            ["5. Réduction", "reduction.py", "Entraînement (sous-découpage 80/20 + CV)", "selection_questions.json"],
            ["6. Seuil", "evaluation.py", "Entraînement, prédictions hors-pli", "seuil dans metadata.json"],
            ["6. Évaluation", "evaluation.py", "Test, une seule fois", "evaluation_test.csv, figure 11"],
            ["7. Application", "app/streamlit_app.py", "Modèle final", "questionnaire en ligne"]]
    st.append(table(flow, [3 * cm, 3.4 * cm, 5.6 * cm, W - 12 * cm]))

    # ---- 2
    st += [P("2. Installation et exécution", "h1"), P("<b>Installation</b> (Python 3.11 ou plus récent) :"),
           code("""
cd pfe_diabete
python -m venv .venv
source .venv/bin/activate        # Windows : .venv\\Scripts\\activate
pip install -r requirements.txt
"""),
           P("<b>Données.</b> Placer <font name='DV-M'>diabetes_binary_health_indicators_BRFSS2015.csv</font> dans "
             "<font name='DV-M'>data/</font> (Kaggle → alexteboul/diabetes-health-indicators-dataset → Download). "
             "S'il est absent, <font name='DV-M'>data.py</font> le télécharge depuis un miroir public identique. "
             "Le chargement du fichier <font name='DV-M'>5050split</font> est refusé par le code."),
           P("<b>Exécution.</b>"),
           code("""
python main.py --sample 30000 --cv 3   # vérifier que tout fonctionne (2-3 min)
python main.py                         # résultats du mémoire (jeu complet, 5 plis)
python main.py --phases 1 2            # dictionnaire + analyse exploratoire
python main.py --phases 5 6            # reprendre après les phases 3-4
jupyter notebook notebooks/01_donnees_et_analyse_exploratoire.ipynb
streamlit run app/streamlit_app.py     # application en local (http://localhost:8501)
python docs/generer_pdf.py             # régénérer le PAS et cette documentation
"""),
           P("Sur un ordinateur portable à 2 cœurs, l'exécution complète prend environ 15 minutes, "
             "dont l'essentiel pour la forêt aléatoire et SMOTE. Le mode <font name='DV-M'>--sample</font> "
             "ne doit servir qu'au développement : ses résultats ne vont pas dans le mémoire."),
           P("<b>Paramètres</b> (fichier <font name='DV-M'>diabete/config.py</font>) :")]
    params = [["Paramètre", "Valeur", "Rôle"],
              ["SEED", str(C.SEED), "Reproductibilité (découpage, modèles, SMOTE)"],
              ["TEST_SIZE", "0,20", "Part du jeu de test stratifié"],
              ["CV_FOLDS", str(C.CV_FOLDS), "Plis de la validation croisée stratifiée"],
              ["TARGET_RECALL", "0,80", "Rappel minimal visé pour le seuil"],
              ["N_QUESTIONS_TARGET", str(C.N_QUESTIONS_TARGET), "Taille visée du questionnaire"],
              ["PR_AUC_TOLERANCE", "0,01", "Perte d'AUC PR acceptée en réduisant le questionnaire"],
              ["EXCLUDE_FROM_QUESTIONNAIRE", "[ ]", "Variables à écarter (ex. questions de diagnostic)"]]
    st.append(table(params, [4.6 * cm, 2 * cm, W - 6.6 * cm]))

    # ---- 3 dictionnaire
    st += [PageBreak(), P("3. Phase 1 — Données et dictionnaire", "h1"),
           P("Source : enquête téléphonique <i>Behavioral Risk Factor Surveillance System</i> (BRFSS) 2015 des "
             "CDC, nettoyée par A. Teboul (Kaggle) ; documentation des variables : UCI Machine Learning "
             "Repository, jeu n° 891. Le fichier binaire non équilibré contient 253 680 adultes et 22 colonnes, "
             "sans valeur manquante. La cible <font name='DV-M'>Diabetes_binary</font> vaut 1 pour un prédiabète "
             "ou un diabète déclaré."),
           P("<b>Attention aux codes.</b> <font name='DV-M'>Age</font>, <font name='DV-M'>GenHlth</font>, "
             "<font name='DV-M'>Education</font> et <font name='DV-M'>Income</font> ne sont pas des valeurs "
             "brutes : ce sont des catégories ordonnées codées par des entiers. Par exemple "
             "<font name='DV-M'>Age = 9</font> signifie 60-64 ans, et <font name='DV-M'>GenHlth = 5</font> "
             "une santé « mauvaise » (l'échelle croît avec la dégradation de l'état de santé).", "box")]
    # Le dictionnaire des données est lu dans diabete/config.py ; un codage de type dict
    # {code: libellé} est mis à plat en texte « 1 = ... ; 2 = ... ».
    dico = [["Variable", "Signification", "Type", "Codage"]]
    for var, m in C.DATA_DICTIONARY.items():
        cod = m["codage"]
        if isinstance(cod, dict):
            cod = " ; ".join(f"{k} = {v}" for k, v in cod.items())
        dico.append([f"<font name='DV-M'>{var}</font>", m["libelle"], m["type"], cod])
    st.append(table(dico, [3.5 * cm, 4.6 * cm, 1.7 * cm, W - 9.8 * cm], font=7.3))
    st += [P("Questions proposées pour le questionnaire", "h2")]
    qs = [["Variable", "Question (traduite du BRFSS)", "Nature"]]
    for var, m in C.DATA_DICTIONARY.items():
        if var != C.TARGET:
            qs.append([f"<font name='DV-M'>{var}</font>", m["question"], m["simplicite"]])
    st.append(table(qs, [3.5 * cm, W - 6.6 * cm, 3.1 * cm], font=7.3))

    # ---- 4 EDA
    # eda_qualite.csv a deux colonnes (indicateur, valeur) : on en fait un dictionnaire
    q = dict(zip(R["eda_qualite"].iloc[:, 0], R["eda_qualite"]["valeur"])) if R["eda_qualite"] is not None else {}
    st += [PageBreak(), P("4. Phase 2 — Analyse exploratoire", "h1"), P("Qualité des données", "h2")]
    if q:
        st.append(table([["Indicateur", "Valeur"],
                         ["Observations", f"{int(q['n_lignes']):,}".replace(",", " ")],
                         ["Valeurs manquantes", f"{int(q['valeurs_manquantes'])}"],
                         ["Doublons (lignes identiques à une précédente)",
                          f"{int(q['doublons']):,}".replace(",", " ") + f" ({pct(q['part_doublons'])})"],
                         ["Taux de diabète parmi les lignes dupliquées", pct(q["taux_diabete_lignes_dupliquees"], 2)],
                         ["Non-diabétiques / diabétiques",
                          f"{int(q['n_non_diabetiques']):,} / {int(q['n_diabetiques']):,}".replace(",", " ")],
                         ["Prévalence", pct(q["prevalence"], 2)],
                         ["Ratio de déséquilibre", fmt(q["ratio_desequilibre"], 1) + " pour 1"]],
                        [8 * cm, 5 * cm]))
    st += [P("Les doublons sont conservés : avec 21 variables surtout binaires, plusieurs répondants peuvent "
             "avoir exactement le même profil (surtout des adultes en bonne santé, d'où leur faible taux de "
             "diabète). Les retirer supprimerait des personnes réelles et biaiserait la prévalence."),
           P("Le déséquilibre (≈ 14 % de positifs) rend l'exactitude trompeuse : prédire « non » pour tout le "
             "monde donne 86 % d'exactitude et 0 % de rappel. L'AUC PR, dont la valeur pour un modèle aléatoire "
             "est égale à la prévalence, est la métrique principale.")]
    st += figure(FIG / "01_repartition_cible.png", W * 0.6, "Figure 1 — Répartition de la variable cible")
    st += figure(FIG / "02_taux_par_variable.png", W, "Figure 2 — Taux de diabète par modalité de chaque variable")
    if R["eda_khi2"] is not None:
        # Jointure des deux tables sur la colonne « variable », puis tri par force d'association
        k = R["eda_khi2"].merge(R["eda_spearman_cible"], on="variable").sort_values("v_cramer", ascending=False)
        rows = [["Variable", "ρ Spearman", "χ²", "ddl", "V de Cramér", "Force"]]
        # Qualification de la force selon des seuils de V de Cramér fixés pour ce rapport
        for _, r in k.iterrows():
            force = "moyenne" if r.v_cramer >= 0.25 else "faible-moyenne" if r.v_cramer >= 0.17 else \
                "faible" if r.v_cramer >= 0.1 else "négligeable"
            rows.append([r.variable, fmt(r.rho, 3), f"{r.chi2:,.0f}".replace(",", " "), str(int(r.ddl)),
                         fmt(r.v_cramer, 3), force])
        st += [P("Corrélations et tests du khi-deux", "h2"),
               P("Toutes les p-valeurs sont inférieures à 10<super>-15</super> : avec n ≈ 250 000, la "
                 "significativité n'informe pas sur l'importance. Le V de Cramér mesure la force de "
                 "l'association. Les variables continues sont discrétisées (IMC selon l'OMS ; jours en "
                 "0 / 1-5 / 6-14 / 15-29 / 30)."),
               table(rows, [4.5 * cm, 2.4 * cm, 2.4 * cm, 1.3 * cm, 2.6 * cm, W - 13.2 * cm], font=7.6)]
    st += figure(FIG / "04_association_cible.png", W, "Figure 3 — Corrélation de Spearman et V de Cramér avec la cible")
    st += figure(FIG / "03_spearman_matrice.png", W * 0.85, "Figure 4 — Matrice des corrélations de Spearman")
    st += figure(FIG / "05_variables_continues.png", W, "Figure 5 — Variables continues selon le statut")

    # ---- 5 modélisation
    st += [PageBreak(), P("5. Phases 3 et 4 — Rééquilibrage et modélisation", "h1"),
           P("Pipeline imbalanced-learn sans fuite", "h2"),
           P("Le jeu est séparé en entraînement (80 %) et test (20 %) avec <font name='DV-M'>stratify=y</font>. "
             "Chaque configuration est un <font name='DV-M'>imblearn.pipeline.Pipeline</font> : "
             "[rééquilibrage] → [standardisation, pour la régression logistique] → modèle. Pendant la "
             "validation croisée, <font name='DV-M'>cross_validate</font> réapplique le pipeline à chaque pli : "
             "SMOTE ou le sous-échantillonnage ne touchent que les plis d'entraînement, et les plis de validation "
             "gardent la distribution réelle."),
           code("""
def make_pipeline(model, strategy):
    steps = []
    if strategy == "sous_echantillonnage":
        steps.append(("reequilibrage", RandomUnderSampler(random_state=42)))
    elif strategy == "smote":
        steps.append(("reequilibrage", SMOTE(random_state=42)))
    if model == "regression_logistique":
        steps.append(("standardisation", StandardScaler()))
    steps.append(("modele", make_estimator(model, weighted=(strategy == "ponderation"))))
    return Pipeline(steps)            # imblearn.pipeline.Pipeline

cross_validate(pipe, X_train, y_train, cv=StratifiedKFold(5, shuffle=True, random_state=42),
               scoring={"rappel": "recall", "precision": "precision", "f1": "f1",
                        "auc_roc": "roc_auc", "auc_pr": "average_precision"})
"""),
           P("Stratégies comparées : aucune (référence), pondération des classes "
             "(<font name='DV-M'>class_weight='balanced'</font>), sous-échantillonnage aléatoire, SMOTE. "
             "Modèles : régression logistique, forêt aléatoire (200 arbres, feuilles ≥ 20), LightGBM "
             "(400 arbres, taux 0,05). Le rappel, la précision et le F1 sont mesurés au seuil 0,5 ; ils dépendent "
             "donc fortement du rééquilibrage, alors que l'AUC PR et l'AUC ROC sont indépendantes du seuil. "
             "C'est pourquoi le choix se fait sur l'AUC PR, le seuil étant réglé ensuite (phase 6).")]
    if R["comparaison_modeles"] is not None:
        cm_ = R["comparaison_modeles"]
        rows = [["Modèle", "Rééquilibrage", "AUC PR", "AUC ROC", "Rappel", "Précision", "F1"]]
        for _, r in cm_.iterrows():
            rows.append([MODELS[r.modele], r.strategie.replace("_", " "),
                         f"{fmt(r.auc_pr_moy)} ± {fmt(r.auc_pr_et)}", fmt(r.auc_roc_moy), fmt(r.rappel_moy),
                         fmt(r.precision_moy), fmt(r.f1_moy)])
        st += [P("Résultats de la validation croisée (moyenne ± écart-type sur 5 plis, classés par AUC PR)", "h2"),
               table(rows, [3.6 * cm, 3.4 * cm, 2.8 * cm, 1.8 * cm, 1.7 * cm, 1.8 * cm, W - 15.1 * cm], font=7.6)]
    st += figure(FIG / "06_comparaison_modeles.png", W, "Figure 6 — Comparaison des modèles et des stratégies")
    if best:
        st.append(P(f"<b>Configuration retenue :</b> {MODELS[best['modele']]} — "
                    f"{STRATEGIES[best['strategie']].lower()} (AUC PR {fmt(best['auc_pr'])}, AUC ROC "
                    f"{fmt(best['auc_roc'])}). Règle : meilleure AUC PR moyenne ; en cas d'écart inférieur à "
                    "0,002, on retient le modèle le plus simple.", "box"))
        st.append(P(RESULT_COMMENTS.get("modeles", "")))

    # ---- 6 réduction
    st += [PageBreak(), P("6. Phase 5 — Réduction du questionnaire", "h1"),
           P("<b>Importance des variables.</b> L'entraînement est redécoupé (80/20). Le modèle retenu est ajusté "
             "sur la première partie ; sur la seconde, on mesure (i) l'importance par permutation : baisse de "
             "l'AUC PR quand on mélange une variable, et (ii) la moyenne des valeurs SHAP absolues."),
           P("<b>Retrait des variables une à une.</b> On part des 21 variables. À chaque étape : score en "
             "validation croisée (3 plis), recalcul de l'importance par permutation sur l'ensemble courant, "
             "retrait de la variable la moins utile. On obtient la courbe « nombre de questions / performance ». "
             "Le nombre retenu est le plus petit dont l'AUC PR reste à moins de 0,01 du maximum, borné entre 8 "
             "et 12 (« une dizaine »).")]
    st += figure(FIG / "09_importance_variables.png", W, "Figure 7 — Importance par permutation et SHAP")
    st += figure(FIG / "07_shap_beeswarm.png", W * 0.8, "Figure 8 — Valeurs SHAP par observation (rouge : valeur élevée de la variable)")
    st += figure(FIG / "08_courbe_questions_performance.png", W, "Figure 9 — Courbe nombre de questions / performance")
    if R["courbe_questions_performance"] is not None:
        cq = R["courbe_questions_performance"].sort_values("n_questions", ascending=False)
        rows = [["Questions", "AUC PR", "AUC ROC", "Variable retirée à l'étape suivante"]]
        for _, r in cq.iterrows():
            rows.append([str(int(r.n_questions)), f"{fmt(r.auc_pr)} ± {fmt(r.auc_pr_et)}", fmt(r.auc_roc),
                         r.retiree_ensuite])
        st.append(table(rows, [2.2 * cm, 3.4 * cm, 2.4 * cm, W - 8 * cm], font=7.6))
    if sel:
        rows = [["#", "Variable", "Question posée", "Nature"]]
        for i, v in enumerate(sel["variables"], 1):
            m = C.DATA_DICTIONARY[v]
            rows.append([str(i), v, m["question"], m["simplicite"]])
        st += [P(f"Questionnaire retenu : {sel['n_questions']} questions", "h2"),
               P(f"AUC PR en validation croisée : {fmt(sel['auc_pr_choisi'])} contre {fmt(sel['auc_pr_max'])} "
                 f"au maximum de la courbe (perte {fmt(sel['perte_auc_pr'])}) ; le seuil de tolérance de 0,01 était "
                 f"atteint dès {sel['k_tolerance']} questions."),
               table(rows, [0.7 * cm, 3.6 * cm, W - 7.6 * cm, 3.3 * cm], font=7.6),
               P(RESULT_COMMENTS.get("reduction", ""))]

    # ---- 7 évaluation
    st += [PageBreak(), P("7. Phase 6 — Seuil et évaluation finale", "h1"),
           P("<b>Choix du seuil sans le test.</b> On calcule les probabilités hors-pli "
             "(<font name='DV-M'>cross_val_predict</font>, 5 plis) du modèle final sur l'entraînement, puis la "
             "courbe précision/rappel. Le seuil retenu est le plus élevé qui garantit un rappel ≥ 0,80 : parmi "
             "les seuils qui détectent au moins 80 % des diabétiques, c'est celui qui donne le moins de fausses "
             "alertes. Le seuil maximisant F2 est donné pour comparaison."),
           P("<b>Évaluation unique.</b> Le modèle est réentraîné sur tout l'entraînement puis appliqué une seule "
             "fois au test. Un fichier <font name='DV-M'>outputs/TEST_DEJA_EVALUE.lock</font> empêche une seconde "
             "évaluation involontaire.")]
    st += figure(FIG / "10_choix_seuil.png", W, "Figure 10 — Choix du seuil (prédictions hors-pli, entraînement)")
    # Tableau comparant les métriques du test au seuil retenu et au seuil par défaut 0,5
    if meta:
        m, m5, ch = meta["metriques_test"], meta["metriques_test_seuil_05"], meta["choix_seuil"]
        st.append(P(f"Seuil retenu : <b>{fmt(ch['seuil'])}</b> (rappel hors-pli {fmt(ch['rappel_oof'])}, "
                    f"précision {fmt(ch['precision_oof'])}). Seuil F2 : {fmt(ch['seuil_f2'])} "
                    f"(rappel {fmt(ch['rappel_f2'])}, précision {fmt(ch['precision_f2'])})."))
        rows = [["Métrique (test, n = " + f"{meta['n_test']:,}".replace(",", " ") + ")",
                 f"Seuil retenu ({fmt(m['seuil'])})", "Seuil 0,5"]]
        for key, lab in [("rappel", "Rappel (sensibilité)"), ("precision", "Précision (VPP)"),
                         ("specificite", "Spécificité"), ("f1", "F1"), ("f2", "F2"),
                         ("auc_roc", "AUC ROC"), ("auc_pr", "AUC PR"),
                         ("taux_positifs_predits", "Part des personnes alertées")]:
            rows.append([lab, fmt(m[key]), fmt(m5[key])])
        for key, lab in [("VP", "Vrais positifs"), ("FN", "Faux négatifs (diabétiques manqués)"),
                         ("FP", "Faux positifs (fausses alertes)"), ("VN", "Vrais négatifs")]:
            rows.append([lab, f"{m[key]:,}".replace(",", " "), f"{m5[key]:,}".replace(",", " ")])
        st.append(table(rows, [7 * cm, 4 * cm, 4 * cm], font=8.2))
        st.append(P(RESULT_COMMENTS.get("test", ""), "box"))
    st += figure(FIG / "11_evaluation_test.png", W, "Figure 11 — Matrice de confusion et courbes sur le jeu de test")

    # ---- 8 application et déploiement
    st += [PageBreak(), P("8. Phase 7 — Application Streamlit et déploiement gratuit", "h1"),
           P("<font name='DV-M'>app/streamlit_app.py</font> lit <font name='DV-M'>models/modele_final.joblib</font> "
             "et <font name='DV-M'>models/metadata.json</font>, puis construit automatiquement le formulaire "
             "pour les seules variables retenues : poids et taille → IMC calculé ; âge en années → code BRFSS ; "
             "listes déroulantes pour la santé perçue, l'éducation et le revenu ; Oui / Non pour les questions "
             "binaires. Le score (0 à 100) est comparé au seuil d'alerte et accompagné d'un conseil (faire "
             "mesurer sa glycémie). Si la liste des questions change, l'application s'adapte sans modification."),
           P("Option A (recommandée) — Streamlit Community Cloud", "h2")]
    st += bullets([
        "Créer un compte GitHub (gratuit) et un dépôt public, par exemple <font name='DV-M'>diabete-silencieux</font>.",
        "Y pousser le projet <b>avec</b> <font name='DV-M'>models/</font> (quelques Mo) mais <b>sans</b> "
        "<font name='DV-M'>data/*.csv</font> (exclu par <font name='DV-M'>.gitignore</font>).",
        "Aller sur share.streamlit.io, se connecter avec GitHub, cliquer « Create app » → « Deploy a public app from GitHub ».",
        "Choisir le dépôt, la branche <font name='DV-M'>main</font> et le fichier principal "
        "<font name='DV-M'>app/streamlit_app.py</font>. Community Cloud lit d'abord "
        "<font name='DV-M'>app/requirements.txt</font> (dossier du fichier principal), sinon celui de la racine.",
        # Version de Python de la machine qui génère ce PDF (supposée être celle de l'entraînement)
        "Dans « Advanced settings », choisir la même version de Python que pour l'entraînement "
        f"({sys.version.split()[0][:4]} ici), puis « Deploy ». L'URL a la forme "
        "<font name='DV-M'>https://&lt;nom&gt;.streamlit.app</font>.",
        "Chaque <font name='DV-M'>git push</font> redéploie l'application automatiquement.",
    ])
    st += [code("""
git init && git add . && git commit -m "PFE diabète silencieux"
git branch -M main
git remote add origin https://github.com/<utilisateur>/diabete-silencieux.git
git push -u origin main
"""),
           P("Option B — Hugging Face Spaces (SDK Docker)", "h2"),
           P("Le SDK Streamlit intégré de Hugging Face est désormais déprécié : on utilise le SDK Docker avec le "
             "<font name='DV-M'>Dockerfile</font> fourni (port 8501).")]
    st += bullets([
        "Créer un compte sur huggingface.co → « New Space » → SDK : Docker (modèle vierge), matériel CPU basique gratuit.",
        "Ajouter en tête du README.md du Space les métadonnées ci-dessous, puis pousser le projet "
        "(git ou glisser-déposer dans l'onglet « Files »).",
        "La construction de l'image prend quelques minutes ; l'URL a la forme "
        "<font name='DV-M'>https://huggingface.co/spaces/&lt;utilisateur&gt;/&lt;space&gt;</font>.",
    ])
    st += [code("""
---
title: Diabète silencieux
sdk: docker
app_port: 8501
---
"""),
           P("Points de vigilance", "h2")]
    st += bullets([
        "<b>Versions identiques.</b> Un modèle <font name='DV-M'>.joblib</font> doit être rechargé avec les mêmes "
        "versions de scikit-learn, imbalanced-learn et LightGBM que lors de l'entraînement ; elles sont figées "
        "dans <font name='DV-M'>app/requirements.txt</font> et notées dans <font name='DV-M'>metadata.json</font>.",
        "<b>Mise en veille.</b> Les offres gratuites endorment l'application après une période sans visite ; le "
        "premier accès la relance en quelques dizaines de secondes. L'ouvrir avant la soutenance.",
        "<b>Données personnelles.</b> L'application ne stocke aucune réponse (calcul en mémoire uniquement).",
        "<b>Avertissement médical.</b> L'application affiche qu'elle ne remplace pas un diagnostic.",
    ])

    # ---- 9 limites
    st += [P("9. Limites et pistes d'amélioration", "h1")]
    st += bullets([
        "<b>Cible auto-déclarée.</b> Les personnes au diabète non diagnostiqué sont codées 0 : le modèle apprend "
        "le diabète <i>connu</i>. Le rappel réel sur le diabète silencieux peut différer.",
        "<b>Population.</b> Adultes américains interrogés en 2015 ; une validation sur des données haïtiennes "
        "(ou une recalibration) serait nécessaire avant tout usage local.",
        "<b>Questions de diagnostic.</b> HighBP, HighChol, Stroke ou HeartDiseaseorAttack supposent un contact "
        "antérieur avec le système de santé. Pour un questionnaire 100 % auto-déclarable, les ajouter à "
        "<font name='DV-M'>EXCLUDE_FROM_QUESTIONNAIRE</font> et relancer les phases 5-6 (puis comparer).",
        "<b>Probabilités non calibrées.</b> Avec pondération ou rééquilibrage, les scores surestiment le risque "
        "absolu. Le seuil compense pour la décision ; une calibration (<font name='DV-M'>CalibratedClassifierCV</font>, "
        "isotonique) permettrait d'afficher une vraie probabilité.",
        "<b>SMOTE et variables binaires.</b> SMOTE interpole des valeurs fractionnaires (ex. 0,37 pour Oui/Non) ; "
        "SMOTENC, conçu pour les variables catégorielles, est une variante à tester.",
        "<b>Hyperparamètres.</b> Réglages raisonnables mais non optimisés ; une recherche (Optuna, "
        "<font name='DV-M'>RandomizedSearchCV</font>) dans la validation croisée peut améliorer l'AUC PR.",
    ])

    # ---- 10 références
    st += [P("10. Références", "h1")]
    st += bullets([
        "Teboul, A. (2021). <i>Diabetes Health Indicators Dataset</i>. Kaggle. "
        "kaggle.com/datasets/alexteboul/diabetes-health-indicators-dataset",
        "UCI Machine Learning Repository. <i>CDC Diabetes Health Indicators</i> (id 891). "
        "archive.ics.uci.edu/dataset/891",
        "Centers for Disease Control and Prevention. <i>Behavioral Risk Factor Surveillance System, 2015 Codebook</i>.",
        "Chawla, N. V. et al. (2002). SMOTE: Synthetic Minority Over-sampling Technique. <i>JAIR</i>, 16, 321-357.",
        "Saito, T. &amp; Rehmsmeier, M. (2015). The precision-recall plot is more informative than the ROC plot "
        "when evaluating binary classifiers on imbalanced datasets. <i>PLoS ONE</i>, 10(3).",
        "Lundberg, S. &amp; Lee, S.-I. (2017). A unified approach to interpreting model predictions. <i>NeurIPS</i>.",
        "Ke, G. et al. (2017). LightGBM: A highly efficient gradient boosting decision tree. <i>NeurIPS</i>.",
        "Lemaître, G., Nogueira, F. &amp; Aridas, C. (2017). Imbalanced-learn. <i>JMLR</i>, 18(17).",
        "Xie, Z. et al. (2019). Building risk prediction models for type 2 diabetes using machine learning "
        "techniques. <i>Preventing Chronic Disease</i>, 16:190109.",
    ])
    doc.build(st, onFirstPage=lambda c, d: None, onLaterPages=footer("Documentation technique"))
    return out


# Commentaires d'interprétation des résultats (docs/commentaires.json, facultatif)
# Ce bloc est au niveau du module : il s'exécute à l'import, donc avant l'appel de build_doc(),
# qui peut ainsi utiliser RESULT_COMMENTS bien qu'il soit défini plus bas dans le fichier.
RESULT_COMMENTS: dict[str, str] = {}
_c = DOCS / "commentaires.json"
if _c.exists():
    RESULT_COMMENTS = json.loads(_c.read_text(encoding="utf-8"))

# Point d'entrée : génère les deux PDF et affiche leurs chemins
if __name__ == "__main__":
    DOCS.mkdir(exist_ok=True)
    print(build_pas())
    print(build_doc())
