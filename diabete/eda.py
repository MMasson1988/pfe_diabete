"""Phase 2 — Analyse exploratoire : qualité, déséquilibre, taux de diabète,
corrélations de Spearman et tests du khi-deux."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from . import config as C
from .plotting import (BLUE, ORANGE, INK2, diverging_cmap, save, style_axes, plt)

# Découpage lisible des variables continues (utilisé pour les taux et le khi-deux)
BINS = {
    "BMI": ([0, 18.5, 25, 30, 35, 40, 200],
            ["<18,5 maigreur", "18,5-24,9 normal", "25-29,9 surpoids",
             "30-34,9 obésité I", "35-39,9 obésité II", "≥40 obésité III"]),
    "MentHlth": ([-1, 0, 5, 14, 29, 30], ["0 j", "1-5 j", "6-14 j", "15-29 j", "30 j"]),
    "PhysHlth": ([-1, 0, 5, 14, 29, 30], ["0 j", "1-5 j", "6-14 j", "15-29 j", "30 j"]),
}


# Libellés courts pour les axes des graphiques
SHORT = {
    "Education": {1: "Aucune", 2: "Primaire", 3: "Second. incompl.", 4: "Secondaire",
                  5: "Sup. 1-3 ans", 6: "Sup. ≥ 4 ans"},
    "Income": {1: "< 10 k$", 2: "10-15 k$", 3: "15-20 k$", 4: "20-25 k$", 5: "25-35 k$",
               6: "35-50 k$", 7: "50-75 k$", 8: "≥ 75 k$"},
}


def binned(df: pd.DataFrame, var: str) -> pd.Series:
    if var in BINS:
        edges, labels = BINS[var]
        return pd.cut(df[var], bins=edges, labels=labels, right=False if var == "BMI" else True)
    return df[var]


def label_of(var: str, code) -> str:
    cod = C.DATA_DICTIONARY[var]["codage"]
    if isinstance(cod, dict):
        return cod.get(int(code), str(code))
    return str(code)


# --------------------------------------------------------------------------------------
# Qualité des données
# --------------------------------------------------------------------------------------
def quality_report(df: pd.DataFrame) -> dict:
    n = len(df)
    dup = int(df.duplicated().sum())
    counts = df[C.TARGET].value_counts().sort_index()
    return dict(
        n_lignes=n, n_colonnes=df.shape[1],
        valeurs_manquantes=int(df.isna().sum().sum()),
        manquantes_par_colonne=df.isna().sum().to_dict(),
        doublons=dup, part_doublons=dup / n,
        taux_diabete_lignes_dupliquees=round(float(df[df.duplicated(keep=False)][C.TARGET].mean()), 4),
        n_non_diabetiques=int(counts.get(0, 0)), n_diabetiques=int(counts.get(1, 0)),
        prevalence=float(df[C.TARGET].mean()),
        ratio_desequilibre=float(counts.get(0, 0) / max(counts.get(1, 1), 1)),
    )


def descriptive_stats(df: pd.DataFrame) -> pd.DataFrame:
    d = df.describe().T[["mean", "std", "min", "25%", "50%", "75%", "max"]]
    d.columns = ["moyenne", "écart-type", "min", "Q1", "médiane", "Q3", "max"]
    return d.round(2)


# --------------------------------------------------------------------------------------
# Taux de diabète selon chaque variable
# --------------------------------------------------------------------------------------
def rate_by_variable(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for var in C.FEATURES:
        g = df.groupby(binned(df, var), observed=True)[C.TARGET].agg(["size", "mean"])
        for mod, r in g.iterrows():
            rows.append(dict(variable=var, modalite=mod if var in BINS else label_of(var, mod),
                             code=mod, effectif=int(r["size"]),
                             taux_diabete=round(100 * r["mean"], 2)))
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------------------
# Corrélations de Spearman
# --------------------------------------------------------------------------------------
def spearman(df: pd.DataFrame) -> pd.DataFrame:
    return df[[C.TARGET] + C.FEATURES].corr(method="spearman")


def spearman_with_target(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for var in C.FEATURES:
        rho, p = stats.spearmanr(df[var], df[C.TARGET])
        rows.append(dict(variable=var, rho=round(rho, 4), p_valeur=p))
    out = pd.DataFrame(rows)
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
    """
    rows = []
    for var in C.FEATURES:
        ct = pd.crosstab(binned(df, var), df[C.TARGET])
        chi2, p, dof, expected = stats.chi2_contingency(ct)
        n = ct.values.sum()
        v = np.sqrt(chi2 / (n * (min(ct.shape) - 1)))
        rows.append(dict(variable=var, chi2=round(chi2, 1), ddl=dof, p_valeur=p,
                         v_cramer=round(v, 4),
                         effectifs_attendus_ok=bool((expected >= 5).all())))
    return pd.DataFrame(rows).sort_values("chi2", ascending=False).reset_index(drop=True)


def mann_whitney(df: pd.DataFrame) -> pd.DataFrame:
    """Comparaison des distributions des variables continues entre les deux groupes."""
    rows = []
    for var in C.CONTINUOUS:
        a = df.loc[df[C.TARGET] == 1, var]
        b = df.loc[df[C.TARGET] == 0, var]
        u, p = stats.mannwhitneyu(a, b, alternative="two-sided")
        rows.append(dict(variable=var, mediane_diabete=a.median(), mediane_non_diabete=b.median(),
                         moyenne_diabete=round(a.mean(), 2), moyenne_non_diabete=round(b.mean(), 2),
                         U=u, p_valeur=p, effet_rang_biserial=round(2 * u / (len(a) * len(b)) - 1, 4)))
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------------------
# Figures
# --------------------------------------------------------------------------------------
def fig_class_balance(df: pd.DataFrame):
    counts = df[C.TARGET].value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(6, 3.2))
    labels = ["Pas de diabète (0)", "Prédiabète / diabète (1)"]
    bars = ax.barh(labels, counts.values, color=[BLUE, ORANGE], height=0.55)
    for b, v in zip(bars, counts.values):
        ax.text(b.get_width() * 1.01, b.get_y() + b.get_height() / 2,
                f"{v:,} ({100 * v / counts.sum():.1f} %)".replace(",", " "),
                va="center", fontsize=9, color=INK2)
    ax.set_xlim(0, counts.max() * 1.35)
    ax.set_title("Répartition de la variable cible", loc="left")
    style_axes(ax, grid="x")
    return save(fig, "01_repartition_cible")


def fig_rates(rates: pd.DataFrame, prevalence: float):
    vars_ = C.FEATURES
    ncols = 3
    nrows = int(np.ceil(len(vars_) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(12, 2.35 * nrows))
    for ax, var in zip(axes.flat, vars_):
        sub = rates[rates.variable == var]
        labels = [SHORT.get(var, {}).get(c, str(m)) for m, c in zip(sub.modalite, sub.code)]
        ax.bar(range(len(sub)), sub.taux_diabete, color=BLUE, width=0.7)
        ax.axhline(100 * prevalence, color=INK2, lw=1, ls="--")
        ax.set_xticks(range(len(sub)))
        rot = 45 if len(sub) > 3 else 0
        ax.set_xticklabels(labels, rotation=rot, ha="right" if rot else "center", fontsize=6.5)
        ax.set_title(var, loc="left", fontsize=9)
        ax.set_ylabel("% diabète", fontsize=7)
        style_axes(ax, grid="y")
    for ax in list(axes.flat)[len(vars_):]:
        ax.axis("off")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.suptitle(f"Taux de diabète par modalité (tirets : prévalence globale {100 * prevalence:.1f} %)",
                 x=0.01, y=1.02, ha="left", fontsize=11)
    return save(fig, "02_taux_par_variable")


def fig_spearman(corr: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(9.5, 8))
    im = ax.imshow(corr.values, cmap=diverging_cmap(), vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr)))
    ax.set_yticks(range(len(corr)))
    ax.set_xticklabels(corr.columns, rotation=90, fontsize=7)
    ax.set_yticklabels(corr.index, fontsize=7)
    for i in range(len(corr)):
        for j in range(len(corr)):
            v = corr.values[i, j]
            if abs(v) >= 0.2 and i != j:
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=5.5,
                        color="white" if abs(v) > 0.55 else "#0b0b0b")
    fig.colorbar(im, ax=ax, shrink=0.75, label="ρ de Spearman")
    ax.set_title("Matrice des corrélations de Spearman (valeurs |ρ| ≥ 0,2 affichées)", loc="left")
    fig.tight_layout()
    return save(fig, "03_spearman_matrice")


def fig_target_assoc(sp: pd.DataFrame, chi: pd.DataFrame):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.5))
    s = sp.iloc[::-1]
    axes[0].barh(s.variable, s.rho, color=[BLUE if r >= 0 else ORANGE for r in s.rho], height=0.65)
    axes[0].axvline(0, color=INK2, lw=0.8)
    axes[0].set_title("Corrélation de Spearman avec la cible", loc="left")
    axes[0].set_xlabel("ρ (bleu : positive, orange : négative)")
    style_axes(axes[0], grid="x")
    c = chi.sort_values("v_cramer")
    axes[1].barh(c.variable, c.v_cramer, color=BLUE, height=0.65)
    axes[1].set_title("Force d'association — V de Cramér (khi-deux)", loc="left")
    axes[1].set_xlabel("V de Cramér")
    style_axes(axes[1], grid="x")
    for ax in axes:
        ax.tick_params(axis="y", labelsize=8)
    fig.tight_layout()
    return save(fig, "04_association_cible")


def fig_continuous(df: pd.DataFrame):
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.4))
    for ax, var in zip(axes, C.CONTINUOUS):
        data = [df.loc[df[C.TARGET] == k, var] for k in (0, 1)]
        bp = ax.boxplot(data, tick_labels=["Non diabète", "Diabète"], patch_artist=True,
                        showfliers=False, widths=0.5, medianprops=dict(color="#0b0b0b"))
        for patch, col in zip(bp["boxes"], [BLUE, ORANGE]):
            patch.set_facecolor(col)
            patch.set_alpha(0.85)
        ax.set_title(var, loc="left")
        style_axes(ax, grid="y")
    fig.suptitle("Distribution des variables continues selon le statut (sans valeurs extrêmes)",
                 x=0.01, y=1.02, ha="left", fontsize=11)
    fig.tight_layout()
    return save(fig, "05_variables_continues")


def run_eda(df: pd.DataFrame, verbose: bool = True) -> dict:
    """Exécute toute la phase 2 et écrit tables (CSV) et figures (PNG)."""
    C.ensure_dirs()
    q = quality_report(df)
    rates = rate_by_variable(df)
    corr = spearman(df)
    sp = spearman_with_target(df)
    chi = chi2_tests(df)
    mw = mann_whitney(df)

    descriptive_stats(df).to_csv(C.TAB_DIR / "eda_statistiques_descriptives.csv")
    rates.to_csv(C.TAB_DIR / "eda_taux_par_variable.csv", index=False)
    corr.round(4).to_csv(C.TAB_DIR / "eda_spearman_matrice.csv")
    sp.to_csv(C.TAB_DIR / "eda_spearman_cible.csv", index=False)
    chi.to_csv(C.TAB_DIR / "eda_khi2.csv", index=False)
    mw.to_csv(C.TAB_DIR / "eda_mann_whitney.csv", index=False)
    pd.Series({k: v for k, v in q.items() if k != "manquantes_par_colonne"}).to_csv(
        C.TAB_DIR / "eda_qualite.csv", header=["valeur"])

    figs = [fig_class_balance(df), fig_rates(rates, q["prevalence"]), fig_spearman(corr),
            fig_target_assoc(sp, chi), fig_continuous(df)]
    if verbose:
        print(f"  {q['n_lignes']:,} lignes, {q['valeurs_manquantes']} manquantes, "
              f"{q['doublons']:,} doublons ({100 * q['part_doublons']:.1f} %), "
              f"prévalence {100 * q['prevalence']:.2f} %")
    return dict(qualite=q, taux=rates, spearman=corr, spearman_cible=sp, khi2=chi,
                mann_whitney=mw, figures=figs)
