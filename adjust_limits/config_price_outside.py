# ──────────────────────────────────────────────────────────────────────────────
# CONFIG_PERIMETER.PY — Parâmetros de Ajuste Periférico
# ──────────────────────────────────────────────────────────────────────────────

# ── Caminhos de Entrada e Saída ───────────────────────────────────────────────
GRID_PATH      = "adjusted_UBERABA_flm_pois.parquet"
SHAPEFILE_PATH  = "limites_uberaba/map-draw.shp"
OUT_PATH     = "adjusted_UBERABA_flm_pois_limites.parquet"

REPORT_PATH = "report_price_outside_adj.csv"
MAP_PATH    = None  # None desativa

# ── Colunas do Dataset ────────────────────────────────────────────────────────
PRICE_COLS      = ["preco_m2_nw", "preco_m2_knn1", "preco_m2_knn2", "preco_m2_knn5","final_ensemble_pred"]
LAT_COL         = "latitude"
LON_COL         = "longitude"


# ── Faixa-alvo ────────────────────────────────────────────────────────────────
TARGET_MODE = "fixo"    # "fixo" | "data_driven"
L_LO        = 200.0     # mínimo após redução
L_HI        = 900.0     # máximo após redução
Q_LO        = 0.10      # percentil inferior (só data_driven)
Q_HI        = 0.90      # percentil superior (só data_driven)

# ── Rank ──────────────────────────────────────────────────────────────────────
RANK_METHOD = "empirical_cdf"  # "empirical_cdf" | "minmax"

# ── Ajuste ────────────────────────────────────────────────────────────────────
ONLY_COMPRESS = True  # garante p' <= p (nunca infla preços)

