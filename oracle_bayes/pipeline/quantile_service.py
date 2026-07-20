# pipeline/quantile_service.py

import pandas as pd

def compute_quantiles(df, variable, taus):
    """
    Computes empirical quantiles of `variable` in `df` at the specified `taus`.
    Returns a DataFrame with columns ['tau', 'q_tau'].
    """
    quantiles_series = df[variable].quantile(taus)
    quantiles_df = quantiles_series.reset_index()
    quantiles_df.columns = ['tau', 'q_tau']
    return quantiles_df
