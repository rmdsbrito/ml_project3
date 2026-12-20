import pickle
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import pandas as pd
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
DADOS = RAIZ / "data" / "classification_task2_train.xlsx"
SAIDA = RAIZ / "best_model" / "model.pkl" 



# Função que calcula as correlações entre todas as variáveis com lag0 e entre todas as variáveis e a PN
def analisar_correlacoes(df, top_n=20, method="spearman", mostrar=False, guardar=False):
    # Filtrar apenas colunas do dia (*_lag0) + variáveis base numéricas
    cols_lag0 = [c for c in df.columns if c.endswith("_lag0")]
    cols_base = [c for c in ["YDOY", "spatial_cluster", "PN"] if c in df.columns]
    cols_dia = cols_lag0 + cols_base

    corr_dia = df[cols_dia].corr(method=method)

    # Correlação de TODAS as 1020 colunas numéricas apenas com PN
    corr_pn = df.corr(numeric_only=True, method=method)["PN"].drop("PN", errors="ignore")
    top_corr_pn = corr_pn.reindex(corr_pn.abs().sort_values(ascending=False).index).head(top_n)

    if mostrar:
        print(f"\n--- Top {top_n} correlações ({method}) com PN ---")
        print(top_corr_pn.round(3))

        # Heatmap só das variáveis *_lag0
        fig, ax = plt.subplots(figsize=(12, 10))
        im = ax.imshow(corr_dia, cmap="coolwarm", vmin=-1, vmax=1)
        ax.set_xticks(range(len(corr_dia.columns)))
        ax.set_yticks(range(len(corr_dia.columns)))
        ax.set_xticklabels(corr_dia.columns, rotation=90, fontsize=8)
        ax.set_yticklabels(corr_dia.columns, fontsize=8)
        ax.set_title(f"Correlação ({method}) - Variáveis do dia (lag0) e PN")
        fig.colorbar(im, ax=ax, shrink=0.8)
        plt.tight_layout()

        if guardar:
            plt.savefig(f"heatmap_lag0_{method}.png", dpi=150, bbox_inches="tight")
        plt.show()

    return corr_dia, top_corr_pn







def main():
    df = pd.read_excel(DADOS).sort_values("Date").reset_index(drop=True)
    print(pd.crosstab(df["Year"], df["PN"]))
    analisar_correlacoes(df, mostrar=False, guardar=False) # Mudar para True se quiser print e guardar


if __name__ == "__main__":
    main()