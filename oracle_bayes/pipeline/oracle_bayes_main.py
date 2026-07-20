# pipeline/oracle_bayes_main.py

import numpy as np
import pandas as pd

from .config import Config
from .data_service import read_data
from .quantile_service import compute_quantiles
from .unweighted_average_service import (
    compute_unweighted_average,
    compute_variance_across_vars
)
from .oracle_bayes_service import (
    apply_oracle_bayes
)

def run_oracle(
    # data_path=None,
    df1,
    k_adjust=None,
    theta_hat_col='unweighted_average',
    k_values = None,
    balance_oracle=None,
    columns_to_average=None,
    columns_to_compute_variance=None,
    variable_for_quantiles=None,  # <-- can be a string (existing column) or a Series/array of prior support
    taus=None,
    enable_shrunk=True,           # <-- new flag to enable/disable shrunk_oracle
    chunk_size = 1000,
    theta_hat=None,
    pasta_chunk=None,
    sigma_squared=None,
    n_workers=None,  # <-- NOVO PARÂMETRO para paralelização
):
    """
    Runs the entire Oracle Bayes pipeline with optional overrides.

    Steps:
      1) Read data
      2) Determine k_values (quantile support) either by computing from df or using user-provided list/Series
      3) Compute unweighted_average
      4) Compute variance_across_vars
      5) Oracle Bayes (PARALELO)
      6) shrunk_oracle (optional, controlled by enable_shrunk)

    :param data_path: path to Parquet file
    :param k_adjust: factor for adjusting variance in Oracle Bayes
    :param balance_oracle: fraction of oracle_bayes in the final shrunk mix
    :param columns_to_average: columns to average for 'unweighted_average'
    :param columns_to_compute_variance: columns to compute variance_across_vars
    :param variable_for_quantiles: either a string (column name) or a pandas Series/NumPy array
    :param taus: array of quantile values (if variable_for_quantiles is a string)
    :param enable_shrunk: if True, also compute 'shrunk_oracle'; if False, skip it
    :param theta_hat: optional override for means used in Oracle Bayes
    :param sigma_squared: optional override for variances used in Oracle Bayes
    :param n_workers: número de workers paralelos (None = cpu_count - 1)
    :return: DataFrame with new columns: unweighted_average, variance_across_vars,
             oracle_bayes, (optional) shrunk_oracle
    """

    # if data_path is None:
    #     data_path = Config.DATA_PATH

    if k_adjust is None:
        k_adjust = Config.K_ADJUST

    if taus is None:
        taus = Config.TAUS

    if columns_to_average is None:
        columns_to_average = Config.COLUMNS_TO_AVERAGE

    if columns_to_compute_variance is None:
        columns_to_compute_variance = Config.COLUMNS_TO_COMPUTE_VARIANCE

    # If user did not specify how much oracle_bayes to mix in shrunk_oracle,
    # fall back to the config
    if balance_oracle is None:
        # you could rename BALANCE_ORACLE -> WEIGHT_SHRUNK_ORACLE in config
        balance_oracle = Config.WEIGHT_SHRUNK_ORACLE

    # 1) Read data
    # df1 = read_data(data_path)
    # Modifiyed to get df1 inputed

    # 2) Determine k_values
    if k_values is not None:
    # Use the user-provided k_values
        pass
    elif isinstance(variable_for_quantiles, str):
        # If variable_for_quantiles is a column name, compute from df
        df_q = compute_quantiles(df1, variable_for_quantiles, taus)
        k_values = df_q['q_tau'].values
    elif variable_for_quantiles is not None:
        # variable_for_quantiles is array-like
        k_values = np.sort(np.array(variable_for_quantiles))
    else:
        # If everything is None, raise an error or revert to defaults
        raise ValueError("No prior provided: both k_values and variable_for_quantiles are None")


    # 3) Compute unweighted_average
    df1 = compute_unweighted_average(df1, columns_to_average)

    # 4) Compute variance_across_vars
    df1 = compute_variance_across_vars(df1, columns_to_compute_variance)

    # ------------------------------------------------------------------------
    # In your original code, there's a project-specific check for "weighted_pred_y_*":
    # if it sees those columns, it sets theta_hat and sigma_squared to None.
    # We'll leave that logic in place, or remove if it isn't needed.
    weighted_columns = {"weighted_pred_y_dom_real", "weighted_pred_rent_total", "weighted_pred_y_mortgages"}
    columns_in_data = set(df1.columns)

    uses_weighted_values = any(col in columns_in_data for col in weighted_columns)
    if uses_weighted_values:
        # If we detect certain columns, we override user's theta_hat and sigma_squared with None
        theta_hat, sigma_squared = None, None
    # ------------------------------------------------------------------------

    # 5) Oracle Bayes (PARALELO - retorna DataFrame com oracle_bayes)
    df1 = apply_oracle_bayes(
        df=df1,
        k_values=k_values,
        k_adjust=k_adjust,
        theta_hat_col=theta_hat_col,
        sigma_squared_col='variance_across_vars',
        chunk_size=chunk_size,
        pasta_chunk=pasta_chunk,
        display_progress=True,
        n_workers=n_workers
    )
    
    # Verifica se oracle_bayes foi adicionada
    if 'oracle_bayes' not in df1.columns:
        raise RuntimeError("Coluna 'oracle_bayes' não foi adicionada ao DataFrame!")

    # 6) shrunk_oracle (optional)
    if enable_shrunk:
        # shrunk_oracle = (1 - balance_oracle)*unweighted_average + (balance_oracle)*oracle_bayes
        df1['shrunk_oracle'] = (1 - balance_oracle) * df1['unweighted_average'] + \
                                balance_oracle * df1['oracle_bayes']

    return df1