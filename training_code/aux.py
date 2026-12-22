import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.svm import SVC

# project paths (relative to this file so it runs from any directory)
RAIZ = Path(__file__).resolve().parents[1]
DADOS = RAIZ / "data" / "classification_task2_train.xlsx"
FIG_DIR = RAIZ / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# reuse the exact same feature engineering, preprocessing, and CV utilities, so every experiment here is directly comparable with train.py
sys.path.insert(0, str(RAIZ / "best_model"))
sys.path.insert(0, str(RAIZ / "training_code"))

from utils import (
    COLUNAS,
    N_CLUSTERS,
    VARS_METEO,
    VAR_CHL,
    JANELA_CURTA,
    JANELA_LONGA,
    ajustar_preprocessamento,
    aplicar_preprocessamento,
    build_X,
    matriz_lags
)
from train import (
    ANOS_VALIDACAO,
    CLASSES,
    balanced_accuracy,
    candidatos,
    carregar_dados,
    folds_cronologicos,
    matriz_confusao,
    recall_por_classe,
    validacao_cruzada,
    SEED
)

# one colour per PN class (0 negligible, 1 low, 2 medium, 3 bloom), used in every plot
CORES_CLASSES = ["#4C72B0", "#DD8452", "#55A868", "#C44E52"]


# names of the 20 'core' features. shared by the experiments that drop the sparse phytoplankton (FITO) features
def _core_20():
    nomes = ["doy_sin", "doy_cos"] + [f"cluster_{c}" for c in range(N_CLUSTERS)]
    for v in VARS_METEO:
        nomes += [f"{v}_lag0", f"{v}_media{JANELA_CURTA}", f"{v}_media{JANELA_LONGA}", f"{v}_tendencia"]
    nomes += [f"{VAR_CHL}_ultimo", f"{VAR_CHL}_media{JANELA_CURTA}", f"{VAR_CHL}_media{JANELA_LONGA}",
              f"{VAR_CHL}_dias_desde_obs"]
    return nomes


# ---------------------------------------------------------------------------
# exploratory data analysis
# ---------------------------------------------------------------------------

# plot overall PN class imbalance and per-year class distribution. justifies class weighting and why only 2018-2020 are used as CV folds (2014 and 2017 contain only class 0, class 1 is concentrated in 2020)
def plot_class_distribution(df, save=True, show=False):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # left: overall counts with percentage labels on top of each bar
    counts = df["PN"].value_counts().reindex(CLASSES, fill_value=0)
    props = counts / counts.sum() * 100
    bars = axes[0].bar([f"Class {c}" for c in CLASSES], counts.values, color=CORES_CLASSES)
    axes[0].set_title("Overall Target Distribution (PN)")
    axes[0].set_ylabel("Number of Samples")
    for bar, cnt, pct in zip(bars, counts.values, props.values):
        axes[0].text(
            bar.get_x() + bar.get_width() / 2,
            cnt + 12,
            f"{cnt}\n({pct:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=9,
        )

    # right: year x class contingency table as stacked bars
    ct = pd.crosstab(df["Year"], df["PN"]).reindex(columns=CLASSES, fill_value=0)
    ct.plot(kind="bar", stacked=True, ax=axes[1], color=CORES_CLASSES)
    axes[1].set_title("PN Class Distribution by Year")
    axes[1].set_xlabel("Year")
    axes[1].set_ylabel("Number of Samples")
    axes[1].legend([f"Class {c}" for c in CLASSES], title="PN")
    axes[1].tick_params(axis="x", rotation=0)

    plt.tight_layout()
    if save:
        plt.savefig(FIG_DIR / "01_class_distribution.png", dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)

    print("\n--- Class distribution by year ---")
    print(ct)


# plot average missing percentage per base variable family (across all lags)
def plot_missing_data(df, save=True, show=False):
    # group the 46 lag columns of each variable under its base name
    lag_cols = [c for c in df.columns if "_lag" in c]
    groups = {}
    for c in lag_cols:
        base = c.split("_lag")[0]
        groups.setdefault(base, []).append(c)

    # mean missing rate over all rows and all lags of each variable
    missing_summary = (
        pd.Series({k: df[v].isna().mean().mean() * 100 for k, v in groups.items()})
        .sort_values(ascending=True)
    )

    fig, ax = plt.subplots(figsize=(10, 7))
    missing_summary.plot(kind="barh", ax=ax, color="#4C72B0")
    ax.set_title("Average Missing Data (%) per Variable Family (All Lags)")
    ax.set_xlabel("Missing Values (%)")
    ax.set_xlim(0, 100)
    ax.axvline(50, color="gray", linestyle="--", linewidth=0.8, label="50% missing")
    ax.axvline(80, color="crimson", linestyle="--", linewidth=0.8, label="80% missing")
    ax.legend()

    plt.tight_layout()
    if save:
        plt.savefig(FIG_DIR / "02_missing_data.png", dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)

    print("\n--- Average missing data (%) per variable family ---")
    print(missing_summary.sort_values(ascending=False).round(2))


# compute Spearman/Pearson correlations among lag0 variables and across all lags against the target PN
def analisar_correlacoes(df, top_n=20, method="spearman", save=True, show=False):
    cols_lag0 = [c for c in df.columns if c.endswith("_lag0")]
    cols_base = [c for c in ["YDOY", "spatial_cluster", "PN"] if c in df.columns]
    cols_dia = cols_lag0 + cols_base

    # Same-day variables only: reveals redundant pairs (e.g. MICRO~DIATO, NANO~HAPTO, PICO~GREEN)
    corr_dia = df[cols_dia].corr(method=method)

    # Correlations of all numeric columns (including all lags) with PN, ranked by |rho|
    corr_pn = df.corr(numeric_only=True, method=method)["PN"].drop("PN", errors="ignore")
    top_corr_pn = corr_pn.reindex(corr_pn.abs().sort_values(ascending=False).index).head(top_n)

    print(f"\n--- Top {top_n} correlations ({method}) with PN ---")
    print(top_corr_pn.round(3))

    fig, ax = plt.subplots(figsize=(12, 10))
    im = ax.imshow(corr_dia, cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr_dia.columns)))
    ax.set_yticks(range(len(corr_dia.columns)))
    ax.set_xticklabels(corr_dia.columns, rotation=90, fontsize=8)
    ax.set_yticklabels(corr_dia.columns, fontsize=8)
    ax.set_title(f"Correlation Matrix ({method}) - Daily Variables (lag0) and PN")
    fig.colorbar(im, ax=ax, shrink=0.8)
    plt.tight_layout()

    if save:
        plt.savefig(FIG_DIR / f"03_correlation_heatmap_{method}.png", dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)

    return corr_dia, top_corr_pn


# ---------------------------------------------------------------------------
# ablation studies
# ---------------------------------------------------------------------------

# helper to run chronological CV on a specific subset of columns and a chosen imputation option without modifying train.py
def _eval_subset(df, X, y, clusters, seasons, col_indices, make_model, option="median_season_cluster"):
    X_sub = X[:, col_indices]
    anos = df["Year"].to_numpy()
    baccs, tamanhos, y_todos, p_todos = [], [], [], []

    for _, tr, va in folds_cronologicos(anos):
        # medians/mean/std are learned on the training fold only (no leakage)
        estado = ajustar_preprocessamento(
            X_sub[tr], clusters[tr], seasons[tr], option=option
        )
        modelo = make_model().fit(
            aplicar_preprocessamento(X_sub[tr], clusters[tr], seasons[tr], estado),
            y[tr],
        )
        pred = modelo.predict(
            aplicar_preprocessamento(X_sub[va], clusters[va], seasons[va], estado)
        )
        baccs.append(balanced_accuracy(y[va], pred))
        tamanhos.append(int(va.sum()))
        y_todos.append(y[va])
        p_todos.append(pred)

    # R_cv: per-year BAcc weighted by fold size; pooled: BAcc of all fold predictions together
    pesos = np.array(tamanhos) / np.sum(tamanhos)
    y_v, p_v = np.concatenate(y_todos), np.concatenate(p_todos)
    return {
        "bacc_cv": float(np.sum(pesos * np.array(baccs))),
        "bacc_global": balanced_accuracy(y_v, p_v),
        "recalls": recall_por_classe(matriz_confusao(y_v, p_v)),
    }


# compare global median vs season median vs (cluster, season) median using identical chronological CV folds
def plot_imputation_ablation(df, X, y, clusters, seasons, make_model, save=True, show=False):
    options = ["median", "median_season", "median_season_cluster"]
    all_idx = list(range(X.shape[1]))     # all 48 features: only the imputation changes
    rows = []
    for opt in options:
        r = _eval_subset(df, X, y, clusters, seasons, all_idx, make_model, option=opt)
        rows.append({
            "Imputation": opt,
            "R_cv": r["bacc_cv"],
            "Pooled BAcc": r["bacc_global"],
            "Rec_0": r["recalls"][0],
            "Rec_1": r["recalls"][1],
            "Rec_2": r["recalls"][2],
            "Rec_3": r["recalls"][3],
        })

    res_df = pd.DataFrame(rows)
    print("\n--- Imputation Strategy Ablation (LogisticRegression C=0.01) ---")
    print(res_df.round(3).to_string(index=False))

    # grouped bars: R_cv and pooled BAcc side by side for each option
    fig, ax = plt.subplots(figsize=(8, 5))
    x_pos = np.arange(len(options))
    width = 0.35
    ax.bar(x_pos - width / 2, res_df["R_cv"], width, label="R_cv (weighted by year)")
    ax.bar(x_pos + width / 2, res_df["Pooled BAcc"], width, label="Pooled BAcc (all folds)")
    ax.set_xticks(x_pos)
    ax.set_xticklabels(options)
    ax.set_ylabel("Balanced Accuracy")
    ax.set_title("Imputation Strategy Comparison (Chronological CV)")
    ax.set_ylim(0, max(res_df["R_cv"].max(), res_df["Pooled BAcc"].max()) + 0.12)
    ax.legend()
    plt.tight_layout()

    if save:
        plt.savefig(FIG_DIR / "04_imputation_ablation.png", dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)

    return res_df


# test how different feature groups in utils.py contribute to performance. directly justifies whether the current 48-feature design helps or hurts
def plot_feature_ablation(df, X, y, clusters, seasons, make_model, save=True, show=False):
    col_to_idx = {c: i for i, c in enumerate(COLUNAS)}

    # feature groups, identified by the name prefixes defined in utils.COLUNAS
    time_cols = [c for c in COLUNAS if c.startswith("doy_")]
    space_cols = [c for c in COLUNAS if c.startswith("cluster_")]
    meteo_cols = [c for c in COLUNAS if c.startswith(("SST_", "UI_"))]
    chl_cols = [c for c in COLUNAS if c.startswith("CHL_")]
    fito_cols = [c for c in COLUNAS if c not in (time_cols + space_cols + meteo_cols + chl_cols)]
    fresh_cols = [c for c in COLUNAS if "dias_desde_obs" in c]
    redundant_fito = [c for c in COLUNAS if c.startswith(("MICRO_", "NANO_", "PICO_"))]  # duplicates of DIATO/HAPTO/GREEN

    # groups are added incrementally, then removed one at a time
    subsets = {
        "All 48 features (baseline)": COLUNAS,
        "Time + Space only": time_cols + space_cols,
        "Time + Space + Meteo": time_cols + space_cols + meteo_cols,
        "Time + Space + Meteo + CHL": time_cols + space_cols + meteo_cols + chl_cols,
        "Time + Space + Meteo + Phyto": time_cols + space_cols + meteo_cols + fito_cols,
        "All WITHOUT freshness": [c for c in COLUNAS if c not in fresh_cols],
        "All WITHOUT clusters": [c for c in COLUNAS if c not in space_cols],
        "All WITHOUT MICRO/NANO/PICO": [c for c in COLUNAS if c not in redundant_fito],
    }

    rows = []
    for name, cols in subsets.items():
        idxs = [col_to_idx[c] for c in cols]
        r = _eval_subset(df, X, y, clusters, seasons, idxs, make_model)
        rows.append({
            "Subset": name,
            "N_feat": len(cols),
            "R_cv": r["bacc_cv"],
            "Pooled BAcc": r["bacc_global"],
            "Rec_0": r["recalls"][0],
            "Rec_1": r["recalls"][1],
            "Rec_2": r["recalls"][2],
            "Rec_3": r["recalls"][3],
        })

    # ascending order so the best subset ends up at the top of the horizontal bar chart
    res_df = pd.DataFrame(rows).sort_values("Pooled BAcc", ascending=True)
    print("\n--- Feature Group Ablation (LogisticRegression C=0.01) ---")
    print(res_df.sort_values("Pooled BAcc", ascending=False).round(3).to_string(index=False))

    fig, ax = plt.subplots(figsize=(10, 6))
    y_pos = np.arange(len(res_df))
    height = 0.35
    ax.barh(y_pos - height / 2, res_df["R_cv"], height, label="R_cv (weighted by year)")
    ax.barh(y_pos + height / 2, res_df["Pooled BAcc"], height, label="Pooled BAcc (all folds)")
    ax.set_yticks(y_pos)
    ax.set_yticklabels([f"{s} ({n})" for s, n in zip(res_df["Subset"], res_df["N_feat"])])
    ax.set_xlabel("Balanced Accuracy")
    ax.set_title("Feature Group Ablation Study (Chronological CV)")
    ax.legend()
    plt.tight_layout()

    if save:
        plt.savefig(FIG_DIR / "05_feature_ablation.png", dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)

    return res_df


# ---------------------------------------------------------------------------
# model comparison
# ---------------------------------------------------------------------------

# run all candidate models from train.py, compare R_cv vs Pooled BAcc, and plot the confusion matrix of the best model (by R_cv)
def plot_model_comparison_and_cm(df, X, y, clusters, seasons, save=True, show=False):
    modelos = candidatos()
    resultados = {}
    rows = []

    for nome, make in modelos.items():
        r = validacao_cruzada(df, X, y, make, clusters, seasons)
        resultados[nome] = r
        rows.append({
            "Model": nome,
            "R_cv": r["bacc_cv"],
            "Pooled BAcc": r["bacc_global"],
        })

    res_df = pd.DataFrame(rows).sort_values("R_cv", ascending=True)

    # horizontal bar chart comparing all models
    fig, ax = plt.subplots(figsize=(10, 6))
    y_pos = np.arange(len(res_df))
    height = 0.35
    ax.barh(y_pos - height / 2, res_df["R_cv"], height, label="R_cv (weighted by year)")
    ax.barh(y_pos + height / 2, res_df["Pooled BAcc"], height, label="Pooled BAcc (all folds)")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(res_df["Model"])
    ax.set_xlabel("Balanced Accuracy")
    ax.set_title("Model Comparison (Chronological CV: 2018-2020)")
    ax.legend()
    plt.tight_layout()

    if save:
        plt.savefig(FIG_DIR / "06_model_comparison.png", dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)

    # confusion matrix (counts + row-normalized recall) for best model. max(..., 1) avoids division by zero for a class with no samples
    melhor = max(resultados, key=lambda n: resultados[n]["bacc_cv"])
    cm = resultados[melhor]["cm"]
    cm_norm = cm.astype(float) / np.maximum(cm.sum(axis=1, keepdims=True), 1)

    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(CLASSES)))
    ax.set_yticks(range(len(CLASSES)))
    ax.set_xticklabels([f"Pred {c}" for c in CLASSES])
    ax.set_yticklabels([f"True {c}" for c in CLASSES])
    ax.set_title(f"Pooled Confusion Matrix: {melhor}\n(R_cv={resultados[melhor]['bacc_cv']:.3f}, Pooled={resultados[melhor]['bacc_global']:.3f})")
    fig.colorbar(im, ax=ax, label="Recall (row-normalized)")

    # annotate each cell with "count (recall)". white text on dark cells for readability
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            text_color = "white" if cm_norm[i, j] > 0.5 else "black"
            ax.text(
                j, i,
                f"{cm[i, j]}\n({cm_norm[i, j]:.2f})",
                ha="center", va="center",
                color=text_color, fontsize=9,
            )

    plt.tight_layout()
    if save:
        plt.savefig(FIG_DIR / "07_confusion_matrix.png", dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)

    return resultados


# compare all candidate models using only the 20 core features. motivation: the phytoplankton features are ~85% missing at lag0 and add noise
def teste_sem_FITO(df, X, y, clusters, seasons):
    idxs = [COLUNAS.index(col) for col in _core_20()]
    X_sub = X[:, idxs]

    # train.py candidates + two extra model families tested only here
    c = candidatos()
    for C in [0.1, 1.0, 10.0]:
        c[f"SVC C={C}"] = (
            lambda C=C: SVC(C=C, kernel="rbf", class_weight="balanced", probability=True, random_state=SEED)
        )

    for s in [2, 5]:
        for prof in [3, 5]:
            c[f"et depth={prof} leaf={s}"] = (
                lambda prof=prof, s=s: ExtraTreesClassifier(
                    n_estimators=300,
                    max_depth=prof,
                    min_samples_leaf=s,
                    class_weight="balanced",
                    n_jobs=-1,
                    random_state=SEED,
                )
            )

    print(f"\n--- Teste sem FITO ({X_sub.shape[1]} features) ---")
    resultados = []
    for nome, make in c.items():
        r = validacao_cruzada(df, X_sub, y, make, clusters, seasons)
        rec = np.round(recall_por_classe(r["cm"]), 2)
        resultados.append((r["bacc_global"], r["bacc_cv"], r["bacc_folds"], nome, rec))

    # sorted by pooled BAcc because is more stable than R_cv, since class 1 has only 1 sample in 2018 and 3 in 2019
    resultados.sort(key=lambda x: x[0], reverse=True)
    for pooled, r_cv, folds, nome, rec in resultados:
        print(
            f"{nome:24s} | BAcc/year {np.round(folds, 3)} | "
            f"R_cv {r_cv:.3f} | pooled {pooled:.3f} | recall {rec}"
        )

    return resultados


# compare LogisticRegression across higher C values and 3 focused feature subsets to locate the bias-variance sweet spot before tuning prediction thresholds
def teste_logreg_e_features(df, X, y, clusters, seasons):
    core_20 = _core_20()
    core_no_clusters = [c for c in core_20 if not c.startswith("cluster_")]
    # DIATO is the phytoplankton group most correlated with PN (|rho| ~0.3)
    diato_cols = [c for c in COLUNAS if c.startswith("DIATO_") or c == "FITO_dias_desde_obs"]

    subsets = {
        "core_20": core_20,
        "core_no_clusters": core_no_clusters,
        "core_20_plus_diato": core_20 + diato_cols,
    }

    # larger C = weaker L2 regularisation (fewer features, so less shrinkage is needed)
    cs = [0.5, 1.0, 2.0, 5.0, 10.0]

    for sub_name, cols in subsets.items():
        idxs = [COLUNAS.index(c) for c in cols if c in COLUNAS]
        X_sub = X[:, idxs]
        print(f"\n--- {sub_name} ({len(idxs)} features) ---")
        for C in cs:
            make = lambda C=C: LogisticRegression(
                C=C, class_weight="balanced", max_iter=5000
            )
            r = validacao_cruzada(df, X_sub, y, make, clusters, seasons)
            rec = np.round(recall_por_classe(r["cm"]), 2)
            print(
                f"logreg C={C:<4} | R_cv {r['bacc_cv']:.3f} | "
                f"pooled {r['bacc_global']:.3f} | recall {rec}"
            )


# ---------------------------------------------------------------------------
# output post-processing: class-probability weights
# ---------------------------------------------------------------------------

# evaluate simple class-probability multipliers on out-of-fold predictions of LogisticRegression (C=1.0) using the core_20 feature subset. prediction becomes argmax(p * w) instead of argmax(p), shifting the decision towards under-predicted classes"""
def teste_pesos_probabilidade(df, X, y, clusters, seasons):
    idxs = [COLUNAS.index(c) for c in _core_20()]
    X_sub = X[:, idxs]

    anos = df["Year"].to_numpy()
    y_todos, p_todos, ano_todos = [], [], []

    # collect out-of-fold predicted probabilities (no leakage)
    for ano, tr, va in folds_cronologicos(anos):
        estado = ajustar_preprocessamento(X_sub[tr], clusters[tr], seasons[tr])
        modelo = LogisticRegression(C=1.0, class_weight="balanced", max_iter=5000)
        modelo.fit(aplicar_preprocessamento(X_sub[tr], clusters[tr], seasons[tr], estado), y[tr])
        probs = modelo.predict_proba(aplicar_preprocessamento(X_sub[va], clusters[va], seasons[va], estado))
        y_todos.append(y[va])
        p_todos.append(probs)
        ano_todos.append(np.full(int(va.sum()), ano))   # remember the year to score per fold

    y_v = np.concatenate(y_todos)
    probs_v = np.vstack(p_todos)    # (n_val_samples, 4)
    anos_v = np.concatenate(ano_todos)

    # baseline (w = [1, 1, 1, 1])
    pred_base = np.argmax(probs_v, axis=1)
    print("\n--- Baseline (no weighting) ---")
    print(f"pooled {balanced_accuracy(y_v, pred_base):.3f} | recall {np.round(recall_por_classe(matriz_confusao(y_v, pred_base)), 2)}")

    # coarse grid over class multipliers (keep w0=1.0 fixed: only the ratios matter for argmax) -> 5^3 = 125 combinations
    melhores = []
    grid = [0.8, 1.0, 1.2, 1.5, 2.0]
    for w1 in grid:
        for w2 in grid:
            for w3 in grid:
                w = np.array([1.0, w1, w2, w3])
                pred = np.argmax(probs_v * w, axis=1)
                pooled = balanced_accuracy(y_v, pred)
                rec = np.round(recall_por_classe(matriz_confusao(y_v, pred)), 2)
                bacc_anos = [
                    balanced_accuracy(y_v[anos_v == a], pred[anos_v == a])
                    for a in ANOS_VALIDACAO
                ]
                melhores.append((pooled, float(np.mean(bacc_anos)), w, bacc_anos, rec))

    melhores.sort(key=lambda x: x[0], reverse=True)
    print("\n--- Top 10 probability weights (ordered by pooled BAcc) ---")
    for pooled, r_cv, w, bacc_anos, rec in melhores[:10]:
        # w is a NumPy array: format with np.round (":.5f" only works for scalars)
        print(
            f"w={np.round(w, 2)} | BAcc/year {np.round(bacc_anos, 3)} | "
            f"mean {r_cv:.3f} | pooled {pooled:.3f} | recall {rec}"
        )


def main():
    df = carregar_dados(DADOS)
    X = build_X(df)
    y = df["PN"].to_numpy(dtype=int)
    clusters = df["spatial_cluster"].to_numpy()
    seasons = df["Season"].astype(str).to_numpy()

    # baseline estimator used for controlled ablation experiments
    make_baseline = lambda: LogisticRegression(C=0.01, class_weight="balanced", max_iter=5000)

    print(f"Loaded dataset: {df.shape[0]} rows, {df.shape[1]} raw cols -> {X.shape[1]} engineered features")

    # set to True to regenerate all the report figures (slower)
    run = False
    if run:
        print(f"Saving figures to: {FIG_DIR}\n")
        plot_class_distribution(df, save=True, show=False)
        plot_missing_data(df, save=True, show=False)
        analisar_correlacoes(df, top_n=20, method="spearman", save=True, show=False)
        plot_imputation_ablation(df, X, y, clusters, seasons, make_baseline, save=True, show=False)
        plot_feature_ablation(df, X, y, clusters, seasons, make_baseline, save=True, show=False)
        plot_model_comparison_and_cm(df, X, y, clusters, seasons, save=True, show=False)

        print("\nAll justification plots generated successfully.")

    # experiments that led to the final choice: core_20 features + LogisticRegression
    teste_sem_FITO(df, X, y, clusters, seasons)
    print("\nFITO Test finalized!!\n")
    teste_logreg_e_features(df, X, y, clusters, seasons)
    print("\nFITO Logreg C expansion and  finalized!!\n")
    teste_pesos_probabilidade(df, X, y, clusters, seasons)
    print("\nFITO Tests with probability weights finalized!!\n")

if __name__ == "__main__":
    main()
