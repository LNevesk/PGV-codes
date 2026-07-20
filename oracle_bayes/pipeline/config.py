# pipeline/config.py

import numpy as np

class Config:
    # DEFAULTS (used if no overrides are provided to run_pipeline)
    
    #DATA_PATH = "MACEIO.parquet"
    VARIABLE_FOR_QUANTILES = "preco_m2_nw"
    TAUS = np.arange(0.001, 1.00, 0.001)
    
    # The columns we use to compute unweighted average
    COLUMNS_TO_AVERAGE = [
        "weighted_pred_y_dom_real",
        "weighted_pred_rent_total",
        "weighted_pred_y_mortgages",
        "pred_imovel"
    ]
    
    # The same columns used for variance
    COLUMNS_TO_COMPUTE_VARIANCE = [
        "weighted_pred_y_dom_real",
        "weighted_pred_rent_total",
        "weighted_pred_y_mortgages",
        "pred_imovel"
    ]
    
    # Default factor for variance adjustment
    K_ADJUST = 0.001
    
    # Default weighting for shrunk_oracle
    # shrunk_oracle = alpha * unweighted_average + (1 - alpha) * oracle_bayes
    # if WEIGHT_SHRUNK_ORACLE = 0.8, alpha = 0.2
    WEIGHT_SHRUNK_ORACLE = 0.8
    
