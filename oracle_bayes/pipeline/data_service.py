# pipeline/data_service.py

import pandas as pd
from .config import Config

def read_data(path=None):
    """
    Reads the parquet file and returns a Pandas DataFrame.
    """
    if path is None:
        path = Config.DATA_PATH
    df = pd.read_parquet(path)
    return df
