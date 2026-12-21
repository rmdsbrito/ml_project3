import numpy as np
import pandas as pd

# each row carries the day itself (lag0) and the previous 45 days (lag1..lag45)
N_LAGS = 46

# complete meteorological variables (0% missing)
VARS_METEO = ["SST", "UI"]

# satellite-derived variables with many missing values (clouds); they are
# strongly skewed (e.g. CHL up to ~60 mg/m3), so log1p is applied before aggregating
VAR_CHL = "CHL"
VARS_FITO = ["DIATO", "DINO", "HAPTO", "GREEN", "PROKAR", "PROCHLO", "MICRO", "NANO", "PICO"]

# temporal windows (inclusive, in lags) used to summarise the history
JANELA_CURTA = 7      # last week
JANELA_MEDIA = 15     # last two weeks
JANELA_LONGA = 45     # whole available history

N_CLUSTERS = 6

def _nomes_colunas():
    """This function facilitates the creation of the column names vector "COLUNAS". It is based on the usage  
    of averages     of previous time frames in order to utilize most of the data"""
    nomes = ["doy_sin", "doy_cos"] + [f"cluster_{c}" for c in range(N_CLUSTERS)]

    for v in VARS_METEO:
        nomes += [f"{v}_lag0", f"{v}_media{JANELA_CURTA}", f"{v}_media{JANELA_LONGA}", f"{v}_tendencia"]

    nomes += [f"{VAR_CHL}_ultimo", f"{VAR_CHL}_media{JANELA_CURTA}", f"{VAR_CHL}_media{JANELA_LONGA}",
              f"{VAR_CHL}_dias_desde_obs"]

    for v in VARS_FITO:
        nomes += [f"{v}_ultimo", f"{v}_media{JANELA_MEDIA}", f"{v}_media{JANELA_LONGA}"]

    # the phytoplankton fractions are always observed (or missing) together,
    # so a single "days since last observation" feature covers the whole group
    nomes += ["FITO_dias_desde_obs"]
    return nomes

COLUNAS = _nomes_colunas() # default dataset column structure


def matriz_lags(df, var, n_lags=N_LAGS):
    """Returns an (n_rows, n_lags) float matrix with columns var_lag0..var_lag{n_lags-1}.
    Columns absent from the DataFrame are treated as missing (NaN)."""
    M = np.full((len(df), n_lags), np.nan, dtype=float)
    for lag in range(n_lags):
        col = f"{var}_lag{lag}"
        if col in df.columns:
            M[:, lag] = pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=float) # Forces a numeric structure
    return M

def media_janela(M, janela):
    """Mean of the observed values in lags 0..janela; NaN if nothing was observed."""
    bloco = M[:, : janela + 1]
    n_obs = np.sum(~np.isnan(bloco), axis=1)
    soma = np.nansum(bloco, axis=1)
    out = np.full(len(M), np.nan)
    tem = n_obs > 0
    out[tem] = soma[tem] / n_obs[tem]
    return out

def ultimo_observado(M):
    """Most recent observed value (smallest lag that is not NaN) and how many days
    ago it was observed. Rows with no observation get NaN and N_LAGS days."""
    observado = ~np.isnan(M)
    tem = observado.any(axis=1)
    idx = np.argmax(observado, axis=1)          # first True = most recent observation

    valor = np.full(len(M), np.nan)
    valor[tem] = M[tem, idx[tem]]

    dias = np.full(len(M), float(M.shape[1]))   # "never seen in the window"
    dias[tem] = idx[tem].astype(float)
    return valor, dias

def build_X(df):
    """Build the numeric feature matrix (n_rows, len(COLUNAS)) from the raw DataFrame.
    The input DataFrame is never modified. The output may still contain NaN for the
    satellite variables never observed in the window; those are filled afterwards
    with the training medians (see ajustar_preprocessamento / aplicar_preprocessamento)."""
    d = {}

    # cyclical encoding of the day of year
    doy = pd.to_datetime(df["Date"]).dt.dayofyear.to_numpy(dtype=float)
    d["doy_sin"] = np.sin(2 * np.pi * doy / 365)
    d["doy_cos"] = np.cos(2 * np.pi * doy / 365)

    # one-hot of the spatial cluster (categorical, 0..5)
    cluster = pd.to_numeric(df["spatial_cluster"], errors="coerce").to_numpy()
    for c in range(N_CLUSTERS):
        d[f"cluster_{c}"] = (cluster == c).astype(float)

    # meteorological variables: current value, short/long means and recent trend
    for v in VARS_METEO:
        M = matriz_lags(df, v)
        d[f"{v}_lag0"] = M[:, 0]
        d[f"{v}_media{JANELA_CURTA}"] = media_janela(M, JANELA_CURTA)
        d[f"{v}_media{JANELA_LONGA}"] = media_janela(M, JANELA_LONGA)
        # last week minus the older part of the history (lags 8..45)
        antigo = media_janela(M[:, JANELA_CURTA + 1:], JANELA_LONGA - JANELA_CURTA - 1)
        d[f"{v}_tendencia"] = d[f"{v}_media{JANELA_CURTA}"] - antigo

    # chlorophyll-a (log scale): last observed value, means and data freshness
    M = np.log1p(np.clip(matriz_lags(df, VAR_CHL), 0, None))
    ultimo, dias = ultimo_observado(M)
    d[f"{VAR_CHL}_ultimo"] = ultimo
    d[f"{VAR_CHL}_media{JANELA_CURTA}"] = media_janela(M, JANELA_CURTA)
    d[f"{VAR_CHL}_media{JANELA_LONGA}"] = media_janela(M, JANELA_LONGA)
    d[f"{VAR_CHL}_dias_desde_obs"] = dias

    # phytoplankton groups / size classes (log scale)
    dias_fito = np.full(len(df), float(N_LAGS))
    for v in VARS_FITO:
        M = np.log1p(np.clip(matriz_lags(df, v), 0, None))
        ultimo, dias = ultimo_observado(M)
        d[f"{v}_ultimo"] = ultimo
        d[f"{v}_media{JANELA_MEDIA}"] = media_janela(M, JANELA_MEDIA)
        d[f"{v}_media{JANELA_LONGA}"] = media_janela(M, JANELA_LONGA)
        dias_fito = np.minimum(dias_fito, dias)
    d["FITO_dias_desde_obs"] = dias_fito

    return np.column_stack([d[c] for c in COLUNAS]).astype(float)

def _preencher_medianas(X, clusters, seasons, estado):
    """Fill NaN in a copy of X using the hierarchy:
    (cluster, season) -> season -> global column median."""
    Xf = X.copy()
    opt = estado["option"]
    med_global = estado["medianas"]
    med_season = estado["medianas_season"]
    med_cs = estado["medianas_season_cluster"]

    for i, j in np.argwhere(np.isnan(Xf)):
        val = None
        if opt == "median_season_cluster":
            val = med_cs.get((int(j), clusters[i], seasons[i]))
        if val is None and opt in ("median_season", "median_season_cluster"):
            val = med_season.get((int(j), seasons[i]))
        if val is None:
            val = med_global[j]
        Xf[i, j] = val
    return Xf


def ajustar_preprocessamento(X, clusters, seasons, option="median_season_cluster"):
    """Learn, from TRAINING data only, the medians used to fill NaN and
    the mean/std used to standardise. Returns plain dicts/NumPy arrays."""
    if option == "default":
        option = "median_season_cluster"
    if option not in ("median", "median_season", "median_season_cluster"):
        raise ValueError(f"Invalid preprocessing option: {option}")

    clusters = np.asarray(clusters)
    seasons = np.asarray(seasons, dtype=str)

    # Global median by column (fallback final)
    medianas = np.zeros(X.shape[1], dtype=float)
    for j in range(X.shape[1]):
        col = X[:, j][~np.isnan(X[:, j])]
        if col.size > 0:
            medianas[j] = float(np.median(col))

    # Median by season
    medianas_season = {}
    if option in ("median_season", "median_season_cluster"):
        for s in np.unique(seasons):
            mask = (seasons == s)
            for j in range(X.shape[1]):
                vals = X[mask, j][~np.isnan(X[mask, j])]
                if vals.size > 0:
                    medianas_season[(int(j), s)] = float(np.median(vals))

    # Median by (spatial_cluster, Season)
    medianas_season_cluster = {}
    if option == "median_season_cluster":
        for c, s in set(zip(clusters, seasons)):
            mask = (clusters == c) & (seasons == s)
            for j in range(X.shape[1]):
                vals = X[mask, j][~np.isnan(X[mask, j])]
                if vals.size > 0:
                    medianas_season_cluster[(int(j), c, s)] = float(np.median(vals))

    estado = {
        "option": option,
        "medianas": medianas,
        "medianas_season": medianas_season,
        "medianas_season_cluster": medianas_season_cluster,
    }

    Xf = _preencher_medianas(X, clusters, seasons, estado)
    mu = Xf.mean(axis=0)
    sd = Xf.std(axis=0)
    sd[sd == 0] = 1.0

    estado["mu"] = mu
    estado["sd"] = sd
    return estado


def aplicar_preprocessamento(X, clusters, seasons, estado):
    """Fill NaN with stored training medians and standardise with stored mean/std."""
    clusters = np.asarray(clusters)
    seasons = np.asarray(seasons, dtype=str)
    Xf = _preencher_medianas(X, clusters, seasons, estado)
    return (Xf - estado["mu"]) / estado["sd"]
