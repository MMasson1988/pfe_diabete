"""Diabète silencieux : démasquer la maladie en 10 questions (PFE L3 IA & Data Mining)."""
# ======================================================================================
# RÔLE DE CE FICHIER : la présence de __init__.py fait du dossier `diabete/` un PACKAGE
# Python. On peut alors écrire `from diabete import config, data` (dans main.py,
# app/streamlit_app.py, docs/generer_pdf.py) et, à l'intérieur du package, utiliser des
# imports relatifs comme `from . import config as C`.
#
# Ce fichier est volontairement minimal : il n'importe aucun sous-module. Ainsi,
# `import diabete` reste instantané et ne charge pas scikit-learn, LightGBM ou SHAP
# tant qu'on n'en a pas besoin (l'application Streamlit n'importe que `config`).
#
# Organisation du package (une phase du projet par module, ou presque) :
#   config.py     constantes partagées (chemins, graine, variables, dictionnaire)
#   data.py       phase 1 : chargement, contrôle du schéma, découpage entraînement/test
#   eda.py        phase 2 : analyse exploratoire
#   modeling.py   phases 3-4 : rééquilibrage et comparaison de modèles
#   reduction.py  phase 5 : réduction du questionnaire
#   evaluation.py phase 6 : choix du seuil et évaluation finale
#   plotting.py   style et sauvegarde des figures
# ======================================================================================

# Numéro de version du package, consultable via `diabete.__version__`
# (convention : MAJEUR.MINEUR.CORRECTIF).
__version__ = "1.0.0"
