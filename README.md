# Diabète silencieux : démasquer la maladie en 10 questions

Projet de fin d'études — Licence 3 Intelligence Artificielle & Data Mining (ESIH / UMP)
Auteur : Moise Masson · Encadrant : Abdelaadim Khriss · Période : 12 octobre – 11 décembre 2026

Questionnaire court qui estime le risque de diabète / prédiabète à partir de l'enquête BRFSS 2015
(CDC Diabetes Health Indicators, fichier binaire **non équilibré**).

## Structure

```
pfe_diabete/
├── main.py                 # pipeline des phases 1 à 6 (ligne de commande)
├── diabete/                # code du projet
│   ├── config.py           # chemins, paramètres, dictionnaire des données
│   ├── data.py             # phase 1 : chargement, contrôle, découpage stratifié
│   ├── eda.py              # phase 2 : qualité, taux, Spearman, khi-deux
│   ├── modeling.py         # phases 3-4 : Pipeline imblearn + validation croisée
│   ├── reduction.py        # phase 5 : permutation, SHAP, élimination une à une
│   ├── evaluation.py       # phase 6 : seuil (courbe P/R) + évaluation unique du test
│   └── plotting.py         # style des figures
├── notebooks/01_donnees_et_analyse_exploratoire.ipynb
├── app/streamlit_app.py    # phase 7 : questionnaire en ligne
├── app/requirements.txt    # dépendances légères pour le déploiement
├── Dockerfile              # déploiement Hugging Face Spaces (SDK Docker)
├── data/                   # CSV (non versionné)
├── outputs/                # figures/ et tables/ produites
└── models/                 # modele_final.joblib + metadata.json
```

## Installation

```bash
python -m venv .venv
source .venv/bin/activate          # Windows : .venv\Scripts\activate
pip install -r requirements.txt
```

Données : déposez `diabetes_binary_health_indicators_BRFSS2015.csv` dans `data/`
(Kaggle, alexteboul/diabetes-health-indicators-dataset). S'il est absent, il est téléchargé
automatiquement depuis un miroir public.

## Exécution

```bash
python main.py --sample 30000 --cv 3   # test rapide du code (2-3 min, résultats indicatifs)
python main.py                         # résultats du mémoire (jeu complet, 5 plis)
python main.py --phases 1 2            # dictionnaire + analyse exploratoire seulement
jupyter notebook notebooks/            # notebook d'analyse exploratoire
streamlit run app/streamlit_app.py     # application locale
```

Le jeu de test n'est évalué **qu'une seule fois** : un fichier `outputs/TEST_DEJA_EVALUE.lock`
bloque toute réévaluation (option `--force-test` pour passer outre, déconseillé).

## Déploiement gratuit

Voir la documentation PDF, section « Déploiement » : Streamlit Community Cloud (recommandé) ou
Hugging Face Spaces (SDK Docker, fichier `Dockerfile` fourni).

> Outil pédagogique de sensibilisation : il ne remplace pas un diagnostic médical.
