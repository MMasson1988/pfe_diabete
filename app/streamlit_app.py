"""
Application Streamlit — « Diabète silencieux : démasquer la maladie en 10 questions ».

Lancement local :   streamlit run app/streamlit_app.py
Le modèle et ses métadonnées sont produits par la phase 6 (python main.py) dans models/.
"""
import json
import sys
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from diabete import config as C  # noqa: E402

MODEL = ROOT / "models" / "modele_final.joblib"
META = ROOT / "models" / "metadata.json"

st.set_page_config(page_title="Diabète silencieux — test de risque", page_icon="🩺",
                   layout="centered")


@st.cache_resource
def load():
    return joblib.load(MODEL), json.loads(META.read_text(encoding="utf-8"))


def ask(var: str):
    """Widget adapté à chaque variable ; renvoie la valeur codée attendue par le modèle."""
    meta = C.DATA_DICTIONARY[var]
    q = meta["question"]
    if var == "BMI":
        c1, c2 = st.columns(2)
        poids = c1.number_input("Poids (kg)", 25.0, 250.0, 70.0, 0.5)
        taille = c2.number_input("Taille (cm)", 120.0, 220.0, 165.0, 0.5)
        imc = poids / (taille / 100) ** 2
        st.caption(f"Indice de masse corporelle calculé : **{imc:.1f} kg/m²**")
        return int(round(min(max(imc, 12), 98)))
    if var == "Age":
        age = st.number_input(q + " (en années)", 18, 110, 45, 1)
        return C.age_to_code(int(age))
    if var == "Sex":
        return 1 if st.radio(q, ["Femme", "Homme"], horizontal=True) == "Homme" else 0
    if var in ("MentHlth", "PhysHlth"):
        return st.slider(q, 0, 30, 0)
    if isinstance(meta["codage"], dict) and var in C.ORDINAL:
        labels = meta["codage"]
        choix = st.selectbox(q, list(labels.values()), index=len(labels) // 2)
        return {v: k for k, v in labels.items()}[choix]
    return 1 if st.radio(q, ["Non", "Oui"], horizontal=True, key=var) == "Oui" else 0


st.title("🩺 Diabète silencieux")
st.markdown("**Démasquer le risque de diabète en une dizaine de questions.** "
            "Répondez aux questions ci-dessous : le modèle estime un score de risque à partir "
            "des réponses de plus de 250 000 adultes (enquête BRFSS 2015, CDC).")

if not MODEL.exists():
    st.error("Modèle introuvable. Lancez d'abord `python main.py` pour produire models/.")
    st.stop()

pipe, meta = load()
features = meta["variables"]
seuil = meta["seuil"]

with st.form("questionnaire"):
    st.subheader(f"Questionnaire ({len(features)} questions)")
    answers = {}
    for i, var in enumerate(features, 1):
        st.markdown(f"**{i}. {C.DATA_DICTIONARY[var]['libelle']}**")
        answers[var] = ask(var)
    submitted = st.form_submit_button("Calculer mon score de risque", type="primary",
                                      use_container_width=True)

if submitted:
    X = pd.DataFrame([answers])[features]
    p = float(pipe.predict_proba(X)[0, 1])
    score = round(100 * p)
    st.divider()
    st.subheader("Résultat")
    c1, c2 = st.columns([1, 2])
    c1.metric("Score de risque", f"{score} / 100")
    c2.progress(min(score, 100) / 100)
    c2.caption(f"Seuil d'alerte du modèle : {100 * seuil:.0f} / 100")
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
