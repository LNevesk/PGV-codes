# pipeline/unweighted_average_service.py

import pandas as pd

def compute_unweighted_average(df, columns_to_average, n_partitions=8):
    df['unweighted_average'] = df[columns_to_average].mean(axis=1)
    return df

def compute_variance_across_vars(df, columns_to_compute_variance):
    """
    Compute the variance across given columns
    and store in 'variance_across_vars'.
    """
    df['variance_across_vars'] = df[columns_to_compute_variance].var(axis=1)
    return df
