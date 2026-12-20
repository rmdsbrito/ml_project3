import pickle
import sys
import numpy as np
import pandas as pd

from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
DADOS = RAIZ / "data" / "classification_task2_train.xlsx"
SAIDA = RAIZ / "best_model" / "model.pkl" 

def build_X(df):
    d = pd.DataFrame(index=df.index)
    
    # cyclical encoding for day of year
    doy = pd.to_datetime(df["Date"]).dt.dayofyear
    d["doy_sin"] = np.sin(2 * np.pi * doy / 365)
    d["doy_cos"] = np.cos(2 * np.pi * doy / 365)
    
    # cast continuous feature and one-hot encode spatial clusters (0–5)
    d["SST"] = df["SST"].astype(float)
    for c in range(6):
        d[f"cluster_{c}"] = (df["spatial_cluster"] == c).astype(float)
        
    return d[COLUNAS].to_numpy(dtype=float)

def main():
    df = pd.read_excel(DADOS).sort_values("Date").reset_index(drop=True)
    # print(df.shape)
    # df.info()
    # print("\n\n\n")
    # print(df['PN'].value_counts(), df['PN'].value_counts(normalize=True))
    # missing = df.isna().mean()*100
    # print(missing.sort_values(ascending=False), missing.head(30))
    # print(df.groupby(['spatial_cluster', 'Season'])['PN'].value_counts())
    print(pd.crosstab(df["Year"], df["PN"]))


if __name__ == "__main__":
    main()