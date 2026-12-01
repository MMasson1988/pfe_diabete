"""
Configuration centrale du projet « Diabète silencieux : démasquer la maladie en 10 questions ».

Toutes les constantes (chemins, graine aléatoire, listes de variables, dictionnaire
des données) sont définies ici pour être partagées par le pipeline, le notebook
et l'application Streamlit.

Place dans le pipeline : ce module ne calcule rien et ne lit aucun fichier ; il ne fait
que définir des valeurs. Il est importé (sous l'alias `C`) par main.py, par tous les
modules du package (data, eda, modeling, reduction, evaluation, plotting), par
app/streamlit_app.py et par docs/generer_pdf.py.

Intérêt : modifier un paramètre (graine, taille du test, rappel visé...) à un seul
endroit le modifie partout, ce qui évite les incohérences entre les phases.
"""
from pathlib import Path

# --------------------------------------------------------------------------------------
# Chemins
# --------------------------------------------------------------------------------------
# pathlib.Path représente un chemin de fichier indépendamment du système (Windows ou
# Linux) ; l'opérateur `/` assemble les morceaux de chemin.
# __file__ = chemin de ce fichier ; resolve() le rend absolu ; parents[0] est le dossier
# diabete/, parents[1] la racine du projet. Les chemins ne dépendent donc pas du dossier
# depuis lequel on lance le script.
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RAW_FILE = DATA_DIR / "diabetes_binary_health_indicators_BRFSS2015.csv"
OUT_DIR = ROOT / "outputs"
FIG_DIR = OUT_DIR / "figures"
TAB_DIR = OUT_DIR / "tables"
MODEL_DIR = ROOT / "models"

# Fichier interdit pour l'évaluation (consigne de l'encadrant)
# Cette version « 50/50 » a été rééquilibrée artificiellement (autant de diabétiques que
# de non-diabétiques). Évaluer dessus donnerait une précision bien plus flatteuse que
# dans la population réelle (13,9 % de positifs). data.load_data refuse ce fichier.
FORBIDDEN_FILE = "diabetes_binary_5050split_health_indicators_BRFSS2015.csv"

# Miroirs publics du fichier non équilibré (utilisés si le CSV n'est pas déjà présent)
# Les deux chaînes ci-dessous, écrites côte à côte sans virgule, sont concaténées
# automatiquement par Python : la liste ne contient donc qu'UNE seule URL.
DATA_URLS = [
    "https://huggingface.co/datasets/jason1966/alexteboul_diabetes-health-indicators-dataset"
    "/resolve/main/diabetes_binary_health_indicators_BRFSS2015.csv",
]

# --------------------------------------------------------------------------------------
# Paramètres généraux
# --------------------------------------------------------------------------------------
# Graine aléatoire unique, passée en `random_state` à toutes les opérations aléatoires
# (découpage, plis de CV, SMOTE, forêts, LightGBM, SHAP...). Elle rend les résultats
# reproductibles : relancer le pipeline redonne les mêmes chiffres. La valeur 42 est
# une convention arbitraire ; seul compte le fait de la fixer.
SEED = 42
TEST_SIZE = 0.20          # 20 % des observations réservées au test final (touché une seule fois)
CV_FOLDS = 5              # validation croisée stratifiée
# Nom de la colonne à prédire : 0 = pas de diabète, 1 = prédiabète ou diabète.
TARGET = "Diabetes_binary"
# Pour un dépistage, rater un malade (faux négatif) coûte plus cher qu'une fausse alerte :
# on fixe donc un rappel minimal (80 % des diabétiques détectés) et on choisit ensuite le
# seuil de décision qui donne la meilleure précision sous cette contrainte.
TARGET_RECALL = 0.80      # rappel visé lors du choix du seuil (phase 6)
N_QUESTIONS_TARGET = 10   # taille visée du questionnaire réduit (phase 5)
PR_AUC_TOLERANCE = 0.01   # perte d'AUC PR acceptée par rapport au modèle complet
# Remarque : AUC PR = aire sous la courbe précision/rappel. Avec des classes
# déséquilibrées, elle est plus exigeante que l'AUC ROC ; sa valeur « au hasard » est
# égale à la prévalence (environ 0,14 ici), et non à 0,5.

# Typologie des 21 variables explicatives. Elle sert à l'analyse exploratoire (eda.py :
# tests et graphiques adaptés à chaque type) et à l'application (affichage des choix).
# Variables continues / de comptage (les autres sont binaires ou ordinales codées)
# BMI = IMC en kg/m² ; MentHlth et PhysHlth = nombre de jours (0 à 30) de mauvaise santé.
CONTINUOUS = ["BMI", "MentHlth", "PhysHlth"]
# Ordinales : codes entiers dont l'ORDRE a un sens (ex. Age 1 = 18-24 ans ... 13 = 80+),
# mais pas les écarts. GenHlth va de 1 (excellente) à 5 (mauvaise) : plus le code est
# élevé, plus la santé perçue est mauvaise.
ORDINAL = ["GenHlth", "Age", "Education", "Income"]
# Binaires : 0 = non, 1 = oui (sauf Sex : 0 = femme, 1 = homme).
BINARY = [
    "HighBP", "HighChol", "CholCheck", "Smoker", "Stroke", "HeartDiseaseorAttack",
    "PhysActivity", "Fruits", "Veggies", "HvyAlcoholConsump", "AnyHealthcare",
    "NoDocbcCost", "DiffWalk", "Sex",
]
# Ordre exact du fichier source
# C'est la liste de référence des variables explicatives (X). Garder un ordre fixe
# garantit que les colonnes sont toujours présentées au modèle dans le même ordre.
FEATURES = [
    "HighBP", "HighChol", "CholCheck", "BMI", "Smoker", "Stroke", "HeartDiseaseorAttack",
    "PhysActivity", "Fruits", "Veggies", "HvyAlcoholConsump", "AnyHealthcare", "NoDocbcCost",
    "GenHlth", "MentHlth", "PhysHlth", "DiffWalk", "Sex", "Age", "Education", "Income",
]

# Variables qu'on peut écarter du questionnaire final si on veut des questions
# « 100 % auto-déclarables » (ne supposant aucun diagnostic médical antérieur).
# Laisser vide pour une sélection purement statistique.
# Exemple : ["HighBP", "HighChol", "Stroke", "HeartDiseaseorAttack"] (variables de type
# « diagnostic antérieur » dans DATA_DICTIONARY). Lue par reduction.backward_elimination.
# `: list[str]` est une annotation de type : elle documente le contenu attendu
# (une liste de chaînes) sans rien imposer à l'exécution.
EXCLUDE_FROM_QUESTIONNAIRE: list[str] = []

# --------------------------------------------------------------------------------------
# Libellés des modalités codées
# --------------------------------------------------------------------------------------
# Dans le CSV, les réponses sont stockées sous forme de codes entiers (convention BRFSS).
# Ces dictionnaires {code: libellé} traduisent les codes en texte lisible pour les
# tableaux, les figures et les menus de l'application.
# Age : 13 tranches de 5 ans (variable _AGEG5YR du BRFSS) ; voir age_to_code plus bas.
AGE_LABELS = {
    1: "18-24 ans", 2: "25-29 ans", 3: "30-34 ans", 4: "35-39 ans", 5: "40-44 ans",
    6: "45-49 ans", 7: "50-54 ans", 8: "55-59 ans", 9: "60-64 ans", 10: "65-69 ans",
    11: "70-74 ans", 12: "75-79 ans", 13: "80 ans et plus",
}
GENHLTH_LABELS = {1: "Excellente", 2: "Très bonne", 3: "Bonne", 4: "Passable", 5: "Mauvaise"}
# Niveaux du système scolaire américain (GED = équivalent du diplôme de fin de lycée).
EDUCATION_LABELS = {
    1: "Jamais scolarisé ou maternelle uniquement",
    2: "Primaire (années 1 à 8)",
    3: "Secondaire incomplet (années 9 à 11)",
    4: "Diplôme de fin de secondaire (année 12 ou GED)",
    5: "Études supérieures 1 à 3 ans (université ou technique)",
    6: "Études supérieures 4 ans ou plus (licence et au-delà)",
}
# Revenu annuel du ménage en dollars américains de 2015, en 8 tranches.
INCOME_LABELS = {
    1: "Moins de 10 000 $", 2: "10 000 à 14 999 $", 3: "15 000 à 19 999 $",
    4: "20 000 à 24 999 $", 5: "25 000 à 34 999 $", 6: "35 000 à 49 999 $",
    7: "50 000 à 74 999 $", 8: "75 000 $ ou plus",
}
# Codage commun à toutes les variables binaires oui/non.
YES_NO = {0: "Non", 1: "Oui"}
SEX_LABELS = {0: "Femme", 1: "Homme"}

# --------------------------------------------------------------------------------------
# Dictionnaire des données (Phase 1)
#   type      : binaire / ordinale / continue
#   codage    : dictionnaire code -> libellé, ou texte pour les variables numériques
#   question  : formulation proposée pour le questionnaire (BRFSS 2015, traduite)
#   simplicite: « auto-déclarable » (aucune connaissance médicale requise)
#               ou « diagnostic antérieur » (suppose qu'un professionnel l'a déjà dit)
#
# Structure : un dictionnaire de dictionnaires. La clé externe est le nom de colonne du
# CSV ; `dict(libelle=..., type=...)` est une autre façon d'écrire {"libelle": ...}.
# Utilisé par data.data_dictionary (tableau de la phase 1), eda.py (libellés des
# graphiques), reduction.py (colonne « simplicite ») et l'application Streamlit
# (texte des questions posées à l'utilisateur).
# --------------------------------------------------------------------------------------
DATA_DICTIONARY = {
    # La cible regroupe prédiabète et diabète dans la classe 1 : l'objectif est de
    # repérer toute personne qui devrait faire un test sanguin.
    "Diabetes_binary": dict(
        libelle="Statut diabétique (variable cible)", type="binaire",
        codage={0: "Pas de diabète", 1: "Prédiabète ou diabète"},
        question="—", simplicite="—"),
    "HighBP": dict(
        libelle="Hypertension artérielle", type="binaire", codage=YES_NO,
        question="Un professionnel de santé vous a-t-il déjà dit que vous aviez une tension artérielle élevée ?",
        simplicite="diagnostic antérieur"),
    "HighChol": dict(
        libelle="Cholestérol élevé", type="binaire", codage=YES_NO,
        question="Un professionnel de santé vous a-t-il déjà dit que votre cholestérol était élevé ?",
        simplicite="diagnostic antérieur"),
    "CholCheck": dict(
        libelle="Contrôle du cholestérol dans les 5 dernières années", type="binaire", codage=YES_NO,
        question="Avez-vous fait contrôler votre cholestérol au cours des 5 dernières années ?",
        simplicite="auto-déclarable"),
    # IMC = poids (kg) / taille (m)². L'application le calcule à partir des deux
    # réponses, puisque peu de gens connaissent leur IMC.
    "BMI": dict(
        libelle="Indice de masse corporelle (IMC)", type="continue",
        codage="kg/m², entier (12 à 98 dans les données) ; calculé à partir du poids et de la taille",
        question="Quels sont votre poids (kg) et votre taille (cm) ?",
        simplicite="auto-déclarable"),
    "Smoker": dict(
        libelle="Fumeur (au moins 100 cigarettes au cours de la vie)", type="binaire", codage=YES_NO,
        question="Avez-vous fumé au moins 100 cigarettes (5 paquets) dans toute votre vie ?",
        simplicite="auto-déclarable"),
    "Stroke": dict(
        libelle="Antécédent d'AVC", type="binaire", codage=YES_NO,
        question="Vous a-t-on déjà dit que vous aviez eu un accident vasculaire cérébral (AVC) ?",
        simplicite="diagnostic antérieur"),
    "HeartDiseaseorAttack": dict(
        libelle="Maladie coronarienne ou infarctus", type="binaire", codage=YES_NO,
        question="Avez-vous déjà eu une maladie coronarienne ou un infarctus du myocarde ?",
        simplicite="diagnostic antérieur"),
    "PhysActivity": dict(
        libelle="Activité physique (30 derniers jours, hors travail)", type="binaire", codage=YES_NO,
        question="Au cours des 30 derniers jours, avez-vous pratiqué une activité physique ou un sport en dehors de votre travail ?",
        simplicite="auto-déclarable"),
    "Fruits": dict(
        libelle="Consommation de fruits au moins une fois par jour", type="binaire", codage=YES_NO,
        question="Mangez-vous des fruits au moins une fois par jour ?",
        simplicite="auto-déclarable"),
    "Veggies": dict(
        libelle="Consommation de légumes au moins une fois par jour", type="binaire", codage=YES_NO,
        question="Mangez-vous des légumes au moins une fois par jour ?",
        simplicite="auto-déclarable"),
    "HvyAlcoholConsump": dict(
        libelle="Forte consommation d'alcool", type="binaire", codage=YES_NO,
        question="Buvez-vous plus de 14 verres d'alcool par semaine (homme) ou plus de 7 (femme) ?",
        simplicite="auto-déclarable"),
    "AnyHealthcare": dict(
        libelle="Couverture santé (assurance, plan prépayé…)", type="binaire", codage=YES_NO,
        question="Avez-vous une forme quelconque de couverture santé ?",
        simplicite="auto-déclarable"),
    "NoDocbcCost": dict(
        libelle="Renoncement au médecin pour raison de coût (12 derniers mois)", type="binaire", codage=YES_NO,
        question="Au cours des 12 derniers mois, avez-vous renoncé à voir un médecin à cause du coût ?",
        simplicite="auto-déclarable"),
    "GenHlth": dict(
        libelle="État de santé général perçu", type="ordinale", codage=GENHLTH_LABELS,
        question="Diriez-vous qu'en général votre santé est : excellente, très bonne, bonne, passable ou mauvaise ?",
        simplicite="auto-déclarable"),
    "MentHlth": dict(
        libelle="Jours de mauvaise santé mentale (30 derniers jours)", type="continue",
        codage="Nombre de jours, de 0 à 30",
        question="Au cours des 30 derniers jours, combien de jours votre santé mentale (stress, déprime, émotions) n'a-t-elle pas été bonne ?",
        simplicite="auto-déclarable"),
    "PhysHlth": dict(
        libelle="Jours de mauvaise santé physique (30 derniers jours)", type="continue",
        codage="Nombre de jours, de 0 à 30",
        question="Au cours des 30 derniers jours, combien de jours votre santé physique (maladie, blessure) n'a-t-elle pas été bonne ?",
        simplicite="auto-déclarable"),
    "DiffWalk": dict(
        libelle="Difficulté sérieuse à marcher ou monter des escaliers", type="binaire", codage=YES_NO,
        question="Avez-vous de sérieuses difficultés à marcher ou à monter des escaliers ?",
        simplicite="auto-déclarable"),
    "Sex": dict(
        libelle="Sexe", type="binaire", codage=SEX_LABELS,
        question="Quel est votre sexe ?", simplicite="auto-déclarable"),
    "Age": dict(
        libelle="Tranche d'âge (13 catégories de 5 ans)", type="ordinale", codage=AGE_LABELS,
        question="Quel âge avez-vous ?", simplicite="auto-déclarable"),
    "Education": dict(
        libelle="Niveau d'études le plus élevé atteint", type="ordinale", codage=EDUCATION_LABELS,
        question="Quel est le plus haut niveau d'études que vous avez atteint ?",
        simplicite="auto-déclarable"),
    "Income": dict(
        libelle="Revenu annuel du ménage (USD, 2015)", type="ordinale", codage=INCOME_LABELS,
        question="Quel est le revenu annuel de votre ménage ?", simplicite="auto-déclarable"),
}


def age_to_code(age_years: int) -> int:
    """Convertit un âge en années vers le code BRFSS (1 à 13).

    Utilisée par l'application Streamlit : l'utilisateur saisit son âge réel, mais le
    modèle a été entraîné sur la tranche d'âge codée. Exemples : 30 ans -> 3 (30-34),
    52 ans -> 7 (50-54), 85 ans -> 13 (80 et plus).

    Paramètre : age_years, l'âge en années entières.
    Renvoie : le code de tranche d'âge (entier de 1 à 13).
    """
    # Première tranche plus large (18-24 ans) : traitée à part. Un âge inférieur à 18
    # (hors du champ de l'enquête) reçoit aussi le code 1.
    if age_years < 25:
        return 1
    if age_years >= 80:
        return 13
    # À partir de 25 ans, tranches régulières de 5 ans : 25-29 -> 2, 30-34 -> 3, etc.
    # `//` est la division entière. Le min(13, ...) est une sécurité : vu le test
    # précédent (>= 80), le résultat ne dépasse jamais 12 ici.
    return min(13, 2 + (age_years - 25) // 5)


def ensure_dirs() -> None:
    """Crée les dossiers de données et de résultats s'ils n'existent pas encore.

    Appelée au début de main.py. parents=True crée aussi les dossiers intermédiaires ;
    exist_ok=True évite une erreur si le dossier existe déjà. Ne renvoie rien.
    """
    for d in (DATA_DIR, OUT_DIR, FIG_DIR, TAB_DIR, MODEL_DIR):
        d.mkdir(parents=True, exist_ok=True)
