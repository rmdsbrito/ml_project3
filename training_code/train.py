import pickle
import sys
import numpy as np
import pandas as pd

from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier

# project root (one level above this script)
RAIZ = Path(__file__).resolve().parents[1]

# feature construction and preprocessing are shared with prediction time
sys.path.insert(0, str(RAIZ / "best_model"))
from utils import build_X, COLUNAS, ajustar_preprocessamento, aplicar_preprocessamento

DADOS = RAIZ / "data" / "classification_task2_train.xlsx"
SAIDA = RAIZ / "best_model" / "model.pkl"

CLASSES = np.array([0, 1, 2, 3])

# Weights for class destribution. Iterated in aux.py
PESOS_PROB = np.array([1.0, 1.0, 1.0, 1.5])

# chronological K-fold: each fold validates one year and trains on ALL previous years
# (expanding window). Only 2018-2020 contain the 4 classes, so they are the validation folds.
ANOS_VALIDACAO = [2018, 2019, 2020]

SEED = 0

def carregar_dados(caminho=DADOS):
    """Read the raw data and sort it explicitly by date (stable, cluster as tie-break)."""
    df = pd.read_excel(caminho)
    df["Date"] = pd.to_datetime(df["Date"])
    return df.sort_values(["Date", "spatial_cluster"], kind="mergesort").reset_index(drop=True)


def folds_cronologicos(anos, anos_validacao=ANOS_VALIDACAO):
    """Yield (year, train_mask, validation_mask): train on years < year, validate on year."""
    for ano in anos_validacao:
        yield ano, anos < ano, anos == ano

def matriz_confusao(y, pred, classes=CLASSES):
    """Rows = true class, columns = predicted class."""
    cm = np.zeros((len(classes), len(classes)), dtype=int)
    for i, ci in enumerate(classes):
        for j, cj in enumerate(classes):
            cm[i, j] = int(np.sum((y == ci) & (pred == cj)))
    return cm

def recall_por_classe(cm):
    """Recall of each class; NaN for classes absent from the true labels."""
    suporte = cm.sum(axis=1)
    rec = np.full(len(cm), np.nan)
    tem = suporte > 0
    rec[tem] = np.diag(cm)[tem] / suporte[tem]
    return rec

def balanced_accuracy(y, pred):
    """Macro-average of the per-class recalls (classes present in y)."""
    return float(np.nanmean(recall_por_classe(matriz_confusao(y, pred))))

def candidatos():
    """Model factories to compare. Every model uses class weights to counter imbalance."""
    c = {}
    for C in [0.01, 0.1, 1.0]:
        c[f"logreg C={C}"] = (lambda C=C: LogisticRegression(
            C=C, class_weight="balanced", max_iter=5000))

    for prof in [4, 8]:
        for folha in [5, 20]:
            c[f"rf depth={prof} leaf={folha}"] = (lambda prof=prof, folha=folha: RandomForestClassifier(
                n_estimators=300, max_depth=prof, min_samples_leaf=folha,
                class_weight="balanced", n_jobs=-1, random_state=SEED))

    for lr in [0.03, 0.1]:
        for prof in [3, 5]:
            c[f"hgb lr={lr} depth={prof}"] = (lambda lr=lr, prof=prof: HistGradientBoostingClassifier(
                learning_rate=lr, max_depth=prof, max_iter=200, min_samples_leaf=20,
                l2_regularization=1.0, class_weight="balanced", random_state=SEED))
    return c

def treinar(make, X_tr, y_tr, clusters_tr, seasons_tr):
    """Fit preprocessing on the training data only, then the classifier."""
    estado = ajustar_preprocessamento(X_tr, clusters_tr, seasons_tr)
    modelo = make().fit(aplicar_preprocessamento(X_tr, clusters_tr, seasons_tr, estado), y_tr)
    return modelo, estado

def validacao_cruzada(df, X, y, make, clusters, seasons):
    """Expanding-window K-fold. R_cv = sum_k m_k / sum_j m_j * R_k (weighted by fold size)."""
    anos = df["Year"].to_numpy()
    baccs, tamanhos, y_todos, p_todos = [], [], [], []
    for ano, tr, va in folds_cronologicos(anos):
        modelo, estado = treinar(make, X[tr], y[tr], clusters[tr], seasons[tr])
        probs = modelo.predict_proba(aplicar_preprocessamento(X[va], clusters[va], seasons[va], estado))
        pred = np.argmax(probs * PESOS_PROB, axis=1)
        baccs.append(balanced_accuracy(y[va], pred))
        tamanhos.append(int(va.sum()))
        y_todos.append(y[va])
        p_todos.append(pred)

    pesos = np.array(tamanhos) / np.sum(tamanhos)
    y_v, p_v = np.concatenate(y_todos), np.concatenate(p_todos)
    return {
        "bacc_folds": np.array(baccs),
        "bacc_cv": float(np.sum(pesos * np.array(baccs))),
        "bacc_global": balanced_accuracy(y_v, p_v),     # all fold predictions pooled
        "cm": matriz_confusao(y_v, p_v),
    }

def main():
    df = carregar_dados()
    X, y = build_X(df), df["PN"].to_numpy(dtype=int)
    print(f"data: {X.shape[0]} rows, {X.shape[1]} features | classes {np.bincount(y, minlength=4)}")
    print(f"validation folds (train on previous years): {ANOS_VALIDACAO}\n")

    modelos = candidatos()
    resultados = {}
    clusters = df["spatial_cluster"].to_numpy()
    seasons = df["Season"].astype(str).to_numpy()
    for nome, make in modelos.items():
        r = validacao_cruzada(df, X, y, make, clusters, seasons)
        resultados[nome] = r
        rec = np.round(recall_por_classe(r["cm"]), 2)
        print(f"{nome:24s} | BAcc per year {np.round(r['bacc_folds'], 3)} | "
              f"R_cv {r['bacc_cv']:.3f} | pooled {r['bacc_global']:.3f} | recall per class {rec}")

    # model selection: highest weighted cross-validation balanced accuracy
    melhor = max(resultados, key=lambda n: resultados[n]["bacc_global"])
    print(f"\nselected: {melhor} (pooled {resultados[melhor]['bacc_global']:.3f} | R_cv {resultados[melhor]['bacc_cv']:.3f})")
    print("pooled validation confusion matrix (rows = true, cols = predicted):")
    print(resultados[melhor]["cm"])

    # deployment model: retrain on all the data (2013-2020), f_final = train(T)
    modelo, estado = treinar(modelos[melhor], X, y, clusters, seasons)

    # only the estimator and plain NumPy state are serialised
    with open(SAIDA, "wb") as f:
        pickle.dump({
            "model": modelo,
            "medianas": estado["medianas"],
            "option": estado["option"],
            "medianas_season": estado["medianas_season"],
            "medianas_season_cluster": estado["medianas_season_cluster"],
            "mu": estado["mu"],
            "sd": estado["sd"],
            "colunas": list(COLUNAS),
            "pesos_prob": PESOS_PROB,
            "nome": melhor,
        }, f)
    print("model.pkl saved in", SAIDA)

if __name__ == "__main__":
    main()
