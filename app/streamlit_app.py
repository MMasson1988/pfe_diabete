"""
Application Streamlit — « Diabète silencieux : démasquer la maladie en 10 questions ».

Lancement local :   streamlit run app/streamlit_app.py
Le modèle et ses métadonnées sont produits par la phase 6 (python main.py) dans models/.

Rôle du fichier : afficher le questionnaire réduit (une dizaine de questions), convertir les
réponses dans le codage BRFSS attendu par le modèle, puis afficher un score de risque sur 100
comparé au seuil d'alerte choisi en phase 6.

Modèle d'exécution de Streamlit (à bien comprendre) : à CHAQUE interaction de l'utilisateur
(clic, saisie, changement de curseur), Streamlit relance tout ce script de haut en bas. Il n'y a
pas de boucle d'événements ni de « callbacks » à écrire : l'interface est simplement redessinée
avec les nouvelles valeurs des widgets. D'où l'intérêt de st.cache_resource (ne pas recharger
le modèle à chaque relance) et de st.form (ne relancer qu'au clic sur le bouton d'envoi).
"""
import json
import sys
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

# Racine du projet = dossier parent de app/. On l'ajoute à sys.path pour pouvoir importer
# le paquet diabete/ (dictionnaire des données, conversion de l'âge) même si l'application
# est lancée depuis un autre dossier.
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from diabete import config as C  # noqa: E402

# Fichiers produits par la phase 6 : le pipeline entraîné (sérialisé avec joblib) et ses
# métadonnées (liste des questions retenues, seuil d'alerte, métriques sur le test).
MODEL = ROOT / "models" / "modele_final.joblib"
META = ROOT / "models" / "metadata.json"

# Configuration de la page : doit être le premier appel Streamlit du script.
st.set_page_config(page_title="Diabète silencieux — test de risque", page_icon="🩺",
                   layout="centered")


# st.cache_resource : le résultat est calculé une seule fois puis gardé en mémoire et partagé
# entre toutes les relances du script et tous les visiteurs. Sans lui, le modèle serait relu
# sur le disque à chaque clic. Il convient aux objets lourds non copiables (modèles, connexions).
@st.cache_resource
def load():
    """Charge le pipeline entraîné et ses métadonnées (une seule fois grâce au cache).

    Renvoie un couple (pipe, meta) : pipe est le pipeline imbalanced-learn/scikit-learn
    sauvegardé par joblib, meta le dictionnaire lu dans metadata.json.
    """
    return joblib.load(MODEL), json.loads(META.read_text(encoding="utf-8"))


def ask(var: str):
    """Widget adapté à chaque variable ; renvoie la valeur codée attendue par le modèle."""
    # Le modèle a été entraîné sur les CODES du BRFSS, pas sur des réponses en clair :
    # chaque branche ci-dessous traduit une réponse « humaine » vers ce codage.
    meta = C.DATA_DICTIONARY[var]
    q = meta["question"]
    # IMC : on demande poids et taille (plus simple que l'IMC), puis IMC = poids / taille².
    # Le BRFSS stocke un IMC entier entre 12 et 98 : on arrondit et on borne à cet intervalle.
    if var == "BMI":
        c1, c2 = st.columns(2)
        poids = c1.number_input("Poids (kg)", 25.0, 250.0, 70.0, 0.5)
        taille = c2.number_input("Taille (cm)", 120.0, 220.0, 165.0, 0.5)
        imc = poids / (taille / 100) ** 2
        st.caption(f"Indice de masse corporelle calculé : **{imc:.1f} kg/m²**")
        return int(round(min(max(imc, 12), 98)))
    # Âge : saisi en années, puis converti en tranche BRFSS de 1 (18-24 ans) à 13 (80 ans et +).
    if var == "Age":
        age = st.number_input(q + " (en années)", 18, 110, 45, 1)
        return C.age_to_code(int(age))
    # Sexe : codage BRFSS 0 = femme, 1 = homme.
    if var == "Sex":
        return 1 if st.radio(q, ["Femme", "Homme"], horizontal=True) == "Homme" else 0
    # Jours de mauvaise santé (0 à 30) : la valeur brute est utilisée telle quelle.
    if var in ("MentHlth", "PhysHlth"):
        return st.slider(q, 0, 30, 0)
    # Variables ordinales (santé perçue, études, revenu) : on affiche les libellés, puis on
    # inverse le dictionnaire {code: libellé} pour retrouver le code du libellé choisi.
    # Le choix par défaut est la modalité du milieu de l'échelle.
    if isinstance(meta["codage"], dict) and var in C.ORDINAL:
        labels = meta["codage"]
        choix = st.selectbox(q, list(labels.values()), index=len(labels) // 2)
        return {v: k for k, v in labels.items()}[choix]
    # Toutes les autres variables sont binaires : Oui = 1, Non = 0. Le paramètre key rend
    # chaque bouton radio unique (deux widgets identiques sans clé provoqueraient une erreur).
    return 1 if st.radio(q, ["Non", "Oui"], horizontal=True, key=var) == "Oui" else 0


# ----------------------------------------------------------------------------- en-tête
st.title("🩺 Diabète silencieux")
st.markdown("**Démasquer le risque de diabète en une dizaine de questions.** "
            "Répondez aux questions ci-dessous : le modèle estime un score de risque à partir "
            "des réponses de plus de 250 000 adultes (enquête BRFSS 2015, CDC).")

# Sans modèle entraîné, l'application ne peut rien calculer : message d'erreur, puis
# st.stop() interrompt l'exécution du script pour cette relance.
if not MODEL.exists():
    st.error("Modèle introuvable. Lancez d'abord `python main.py` pour produire models/.")
    st.stop()

# Les questions affichées ne sont pas codées en dur : elles viennent de metadata.json.
# Si la phase 5 retient d'autres variables, l'application s'adapte toute seule.
pipe, meta = load()
features = meta["variables"]
seuil = meta["seuil"]

# st.form regroupe les widgets : modifier une réponse ne relance PAS le script ; la relance
# n'a lieu qu'au clic sur le bouton d'envoi, et submitted vaut alors True pour cette relance.
with st.form("questionnaire"):
    st.subheader(f"Questionnaire ({len(features)} questions)")
    answers = {}
    for i, var in enumerate(features, 1):
        st.markdown(f"**{i}. {C.DATA_DICTIONARY[var]['libelle']}**")
        answers[var] = ask(var)
    submitted = st.form_submit_button("Calculer mon score de risque", type="primary",
                                      use_container_width=True)

# ----------------------------------------------------------------------------- résultat
if submitted:
    # Un DataFrame d'une seule ligne, avec les colonnes dans l'ordre exact de l'entraînement.
    X = pd.DataFrame([answers])[features]
    # predict_proba renvoie [[P(classe 0), P(classe 1)]] : on garde le score de la classe 1
    # (prédiabète ou diabète) et on l'exprime sur 100 pour l'affichage.
    p = float(pipe.predict_proba(X)[0, 1])
    score = round(100 * p)
    st.divider()
    st.subheader("Résultat")
    c1, c2 = st.columns([1, 2])
    c1.metric("Score de risque", f"{score} / 100")
    c2.progress(min(score, 100) / 100)
    c2.caption(f"Seuil d'alerte du modèle : {100 * seuil:.0f} / 100")
    # Seuil d'alerte : choisi en phase 6 sur l'entraînement pour obtenir un rappel ≥ 0,80
    # (on préfère quelques fausses alertes à des diabétiques manqués). Ce n'est pas 0,5.
    if p >= seuil:
        st.warning("**Risque élevé.** Votre profil ressemble à celui de personnes atteintes de "
                   "diabète ou de prédiabète. Nous vous conseillons de faire mesurer votre "
                   "glycémie (glycémie à jeun ou HbA1c) auprès d'un professionnel de santé.")
    else:
        st.success("**Risque faible selon ce questionnaire.** Cela n'exclut pas un diabète : "
                   "un dépistage régulier reste recommandé, surtout après 45 ans ou en cas de "
                   "surpoids.")
    st.caption("Le score n'est pas une probabilité calibrée : il sert à classer les profils "
               "par rapport au seuil d'alerte, choisi pour détecter environ "
               f"{100 * meta['metriques_test']['rappel']:.0f} % des personnes diabétiques.")

# Encadré repliable : rappel des performances mesurées une seule fois sur le jeu de test.
# Le .replace(",", " ") final transforme le séparateur de milliers anglais en espace.
with st.expander("À propos du modèle"):
    m = meta["metriques_test"]
    st.markdown(
        f"- Modèle : **{meta['modele_libelle']}** ({meta['strategie_libelle'].lower()})\n"
        f"- Évalué une seule fois sur {meta['n_test']:,} personnes jamais vues à l'entraînement\n"
        f"- Rappel (sensibilité) : **{100 * m['rappel']:.1f} %** — part des diabétiques détectés\n"
        f"- Précision : **{100 * m['precision']:.1f} %** — part des alertes qui sont de vrais cas "
        f"(prévalence : {100 * m['prevalence']:.1f} %)\n"
        f"- AUC ROC : {m['auc_roc']:.3f} · AUC PR : {m['auc_pr']:.3f}".replace(",", " "))
    st.caption("Projet de fin d'études — Licence 3 Intelligence Artificielle & Data Mining, "
               "ESIH / UMP. Outil pédagogique de sensibilisation : il ne remplace pas un "
               "diagnostic médical.")
