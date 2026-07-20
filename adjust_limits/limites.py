"""
price_outside_adj.py
--------------------
Ajusta (comprime) as colunas de preço APENAS nos pontos FORA do shapefile.
Pontos DENTRO do shapefile permanecem inalterados.

Execução:
    python price_outside_adj.py
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)


# ──────────────────────────────────────────────────────────────────────────────
# CONFIG (dataclass interno)
# ──────────────────────────────────────────────────────────────────────────────

@dataclass
class OutsideAdjConfig:
    # I/O
    grid_path:           str
    shapefile_path:      str
    out_path:            str
    price_cols:          List[str]
    report_path:         Optional[str] = None
    map_path:            Optional[str] = None

    # Colunas
    lat_col:  str = "latitude"
    lon_col:  str = "longitude"

    # Faixa-alvo
    target_mode: str   = "fixo"  # "fixo" | "data_driven"
    L_lo:        float = 200.0
    L_hi:        float = 900.0
    q_lo:        float = 0.10
    q_hi:        float = 0.90

    # Rank
    rank_method: str = "empirical_cdf"

    # Ajuste
    only_compress:  bool = True  # garante p' <= p (nunca infla preços)


# ──────────────────────────────────────────────────────────────────────────────
# 1. LOAD + SPATIAL JOIN
# ──────────────────────────────────────────────────────────────────────────────
def _load_and_mask(grid_path: str, shapefile_path: str, lat_col: str, lon_col: str) -> pd.DataFrame:
    """
    Carrega grid e faz spatial join com o shapefile.
    Se a geometria for LineString (contorno), converte para Polygon automaticamente.
    """
    import geopandas as gpd
    from shapely.geometry import Polygon, LineString, MultiLineString
    from shapely.ops import polygonize, unary_union

    log.info("Carregando grid: %s", grid_path)
    grid = pd.read_parquet(grid_path)
    log.info("     grid: %d linhas.", len(grid))

    log.info("Lendo shapefile: %s", shapefile_path)
    try:
        gdf_poly = gpd.read_file(shapefile_path)
    except Exception as e:
        raise RuntimeError(f"Falha ao ler shapefile: {e}")

    if lat_col not in grid.columns or lon_col not in grid.columns:
        raise ValueError(f"Colunas '{lat_col}' e/ou '{lon_col}' ausentes no grid.")

    # ── Converte LineString/MultiLineString em Polygon ──────────────────────
    geom_types = gdf_poly.geometry.type.unique()
    log.info("Tipo(s) de geometria no shapefile: %s", list(geom_types))

    needs_conversion = any(t in ("LineString", "MultiLineString") for t in geom_types)

    if needs_conversion:
        log.info("Geometria é LineString — convertendo para Polygon...")

        lines = []
        for geom in gdf_poly.geometry:
            if geom is None or geom.is_empty:
                continue
            if isinstance(geom, LineString):
                lines.append(geom)
            elif isinstance(geom, MultiLineString):
                lines.extend(geom.geoms)
            else:
                lines.append(geom)

        # polygonize fecha os contornos e cria Polygon(s)
        merged = unary_union(lines)
        polygons = list(polygonize(merged))

        if not polygons:
            # fallback: tenta fechar manualmente a primeira LineString
            log.warning("polygonize falhou — tentando fechamento manual...")
            coords = list(lines[0].coords)
            if coords[0] != coords[-1]:
                coords = coords + [coords[0]]
            polygons = [Polygon(coords)]

        gdf_poly = gpd.GeoDataFrame(
            {"geometry": polygons},
            crs=gdf_poly.crs or "EPSG:4326",
        )
        log.info("Convertido: %d polígono(s) criado(s).", len(polygons))

    # ── Spatial join ───────────────────────────────────────────────────────
    log.info("Criando GeoDataFrame com os pontos do grid...")
    gdf_pts = gpd.GeoDataFrame(
        grid,
        geometry=gpd.points_from_xy(grid[lon_col], grid[lat_col]),
        crs="EPSG:4326",
    )

    if gdf_poly.crs is None:
        gdf_poly = gdf_poly.set_crs("EPSG:4326")
    elif gdf_poly.crs != gdf_pts.crs:
        gdf_poly = gdf_poly.to_crs(gdf_pts.crs)

    log.info("Realizando spatial join (pontos vs polígonos)...")
    joined = gpd.sjoin(gdf_pts, gdf_poly[["geometry"]], how="left", predicate="within")

    gdf_pts["inside_shapefile"] = joined["index_right"].notna()

    n_inside  = int(gdf_pts["inside_shapefile"].sum())
    n_outside = len(gdf_pts) - n_inside
    log.info("     %d pontos DENTRO | %d pontos FORA do shapefile.", n_inside, n_outside)

    return gdf_pts.drop(columns=["geometry"])

# ──────────────────────────────────────────────────────────────────────────────
# 2. HELPERS
# ──────────────────────────────────────────────────────────────────────────────

def _rank_normalize(p: np.ndarray, method: str) -> np.ndarray:
    """Normaliza rank para [0,1] preservando ordem."""
    n = len(p)
    if n == 0:
        return p.copy()
    if n == 1:
        return np.array([0.5])
    if method == "empirical_cdf":
        order        = np.argsort(p)
        ranks        = np.empty(n, dtype=float)
        ranks[order] = np.arange(1, n + 1)
        return ranks / (n + 1)
    else:  # minmax
        lo, hi = p.min(), p.max()
        return np.full(n, 0.5) if hi == lo else (p - lo) / (hi - lo)


def _target_range(
    cfg: OutsideAdjConfig,
    price_col: str,
    df: pd.DataFrame,
) -> Tuple[float, float]:
    """Retorna faixa alvo (L_lo, L_hi) fixa ou baseada em dados."""
    if cfg.target_mode == "fixo":
        return cfg.L_lo, cfg.L_hi

    # data_driven: calcula a partir dos pontos FORA
    outside = df[~df["inside_shapefile"]]
    if price_col in outside.columns:
        vals = outside[price_col].dropna().values
        if len(vals) >= 10:
            return float(np.quantile(vals, cfg.q_lo)), float(np.quantile(vals, cfg.q_hi))

    log.warning("data_driven sem dados suficientes para '%s' → fallback fixo.", price_col)
    return cfg.L_lo, cfg.L_hi


# ──────────────────────────────────────────────────────────────────────────────
# 3. REMAP DOS PONTOS FORA
# ──────────────────────────────────────────────────────────────────────────────
def _remap_outside(
    df:         pd.DataFrame,
    cfg:        OutsideAdjConfig,
) -> pd.DataFrame:
    """
    Aplica compressão APENAS nos pontos FORA do shapefile.
    Pontos dentro permanecem inalterados.
    """
    df = df.copy()

    # Cria colunas ajustadas
    for pc in cfg.price_cols:
        df[f"{pc}_outside_adj"] = df[pc].copy()

    # Mascara: apenas pontos FORA serão ajustados
    mask_outside = ~df["inside_shapefile"]
    n_adjust = int(mask_outside.sum())

    if n_adjust == 0:
        log.warning("Nenhum ponto FORA do shapefile para ajustar.")
        return df

    log.info("Remapeando %d pontos FORA do shapefile...", n_adjust)

    for pc in cfg.price_cols:
        L_lo, L_hi = _target_range(cfg, pc, df)

        # Só pega os valores dos pontos FORA
        p_orig = df.loc[mask_outside, pc].astype(float)

        # Identifica NaNs DENTRO dessa fatia
        valid_local = p_orig.notna()
        
        # Cria mascara FULL alinhada ao dataframe
        valid = np.zeros(len(df), dtype=bool)
        valid_indices = p_orig.index[valid_local]
        valid[valid_indices] = True

        if not valid.any():
            log.warning("Todos os pontos FORA para '%s' são NaN.", pc)
            continue

        # Extrai só os válidos para processar
        p_v = p_orig[valid_local].values

        # Normalização por rank para preservar ordering interno
        u_v = _rank_normalize(p_v, cfg.rank_method)

        # Escala para faixa alvo
        p_adj = L_lo + (L_hi - L_lo) * u_v

        # Se only_compress, garante nunca aumentar preço
        if cfg.only_compress:
            p_adj = np.minimum(p_v, p_adj)

        # Escreve de volta nos índices corretos do dataframe
        df.loc[valid_indices, f"{pc}_outside_adj"] = p_adj

    log.info("     %d pontos ajustados com sucesso.", int(valid.sum()))

    return df

# ──────────────────────────────────────────────────────────────────────────────
# 4. RELATÓRIO
# ──────────────────────────────────────────────────────────────────────────────

def _build_report(df: pd.DataFrame, cfg: OutsideAdjConfig) -> pd.DataFrame:
    """Relatório resumido da redução por coluna de preço."""
    rows = []

    inside = df[df["inside_shapefile"]]
    outside = df[~df["inside_shapefile"]]

    row = {
        "total_pontos": len(df),
        "dentro_shapefile": len(inside),
        "fora_shapefile": len(outside),
    }

    for pc in cfg.price_cols:
        adj_col = f"{pc}_outside_adj"

        # Dentro: deve permanecer igual
        m_dentro_orig = inside[pc].median() if inside[pc].notna().any() else np.nan
        m_dentro_adj  = inside[adj_col].median() if adj_col in inside.columns and inside[adj_col].notna().any() else np.nan

        # Fora: sofreu ajuste
        m_fora_orig = outside[pc].median() if outside[pc].notna().any() else np.nan
        m_fora_adj  = outside[adj_col].median() if adj_col in outside.columns and outside[adj_col].notna().any() else np.nan

        # Redução percentual média fora
        red_pct = (m_fora_orig - m_fora_adj) / m_fora_orig * 100 if m_fora_orig and m_fora_orig > 0 else np.nan

        row[f"mediana_dentro_{pc}"]   = round(m_dentro_orig, 2)
        row[f"mediana_fora_orig_{pc}"] = round(m_fora_orig, 2)
        row[f"mediana_fora_adj_{pc}"]  = round(m_fora_adj, 2)
        row[f"reducao_pct_fora_{pc}"]  = round(red_pct, 2)

    return pd.DataFrame([row])


# ──────────────────────────────────────────────────────────────────────────────
# 5. MAPA FOLIUM
# ──────────────────────────────────────────────────────────────────────────────

def _build_map(df: pd.DataFrame, cfg: OutsideAdjConfig, price_col: str) -> None:
    """Gera mapa interativo mostrando pontos dentro vs fora."""
    try:
        import folium
        from branca.colormap import LinearColormap
    except ImportError:
        log.warning("folium/branca não instalados — mapa ignorado.")
        return

    adj_col = f"{price_col}_outside_adj"
    pts = df.dropna(subset=["latitude", "longitude", price_col]).copy()

    if pts.empty:
        log.warning("Nenhum ponto válido para o mapa.")
        return

    center = [pts["latitude"].mean(), pts["longitude"].mean()]
    m = folium.Map(location=center, zoom_start=11, tiles="cartodbpositron")

    # Cores diferentes para dentro/fora
    vmin = float(pts[[price_col, adj_col]].min().min())
    vmax = float(pts[[price_col, adj_col]].max().max())
    cmap = LinearColormap(["#ffeda0", "#003f5c"], vmin=vmin, vmax=vmax,
                          caption=f"R$ — {price_col}")
    m.add_child(cmap)

    # Camada: pontos DENTRO (não ajustados)
    fg_inside = folium.FeatureGroup(name="Dentro Shapefile", show=True)
    for _, row in pts[pts["inside_shapefile"]].iterrows():
        v = row.get(price_col, np.nan)
        if pd.isna(v):
            continue
        folium.CircleMarker(
            location=[row["latitude"], row["longitude"]],
            radius=5,
            color="#2ca25f",
            fill=True,
            fill_opacity=0.7,
            tooltip=folium.Tooltip(f"Dentro: R$ {v:,.0f}"),
        ).add_to(fg_inside)
    fg_inside.add_to(m)

    # Camada: pontos FORA (ajustados)
    fg_outside = folium.FeatureGroup(name="Fora Shapefile (Ajustado)", show=True)
    for _, row in pts[~pts["inside_shapefile"]].iterrows():
        v_orig = row.get(price_col, np.nan)
        v_adj  = row.get(adj_col, np.nan)
        if pd.isna(v_orig) or pd.isna(v_adj):
            continue
        red = (v_orig - v_adj) / v_orig * 100
        folium.CircleMarker(
            location=[row["latitude"], row["longitude"]],
            radius=5,
            color="#fc4343",
            fill=True,
            fill_opacity=0.7,
            tooltip=folium.Tooltip(
                f"Fora: Original R$ {v_orig:,.0f}<br>"
                f"Ajustado: R$ {v_adj:,.0f}<br>"
                f"Redução: {red:.1f}%"
            ),
        ).add_to(fg_outside)
    fg_outside.add_to(m)

    folium.LayerControl().add_to(m)
    m.save(cfg.map_path)
    log.info("Mapa salvo em %s", cfg.map_path)


# ──────────────────────────────────────────────────────────────────────────────
# RUNNER
# ──────────────────────────────────────────────────────────────────────────────

def run(cfg: OutsideAdjConfig) -> pd.DataFrame:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s  %(message)s")

    log.info("1/4  Carregando grid e aplicando máscara do shapefile...")
    df = _load_and_mask(cfg.grid_path, cfg.shapefile_path, cfg.lat_col, cfg.lon_col)

    log.info("2/4  Remapeando preços dos pontos FORA (mode=%s)...", cfg.target_mode)
    df = _remap_outside(df, cfg)

    log.info("3/4  Gravando parquet → %s", cfg.out_path)
    df.to_parquet(cfg.out_path, index=False)

    if cfg.report_path:
        log.info("4/4  Gerando relatório...")
        report = _build_report(df, cfg)
        report.to_csv(cfg.report_path, index=False)
        log.info("     Relatório → %s", cfg.report_path)

    if cfg.map_path and cfg.price_cols:
        log.info("Gerando mapa Folium...")
        _build_map(df, cfg, cfg.price_cols[0])

    log.info("Concluído.")
    return df


# ──────────────────────────────────────────────────────────────────────────────
# ENTRY POINT
# ──────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import config_price_outside as C

    cfg = OutsideAdjConfig(
        grid_path      = C.GRID_PATH,
        shapefile_path = C.SHAPEFILE_PATH,
        out_path       = C.OUT_PATH,
        price_cols     = C.PRICE_COLS,
        report_path    = C.REPORT_PATH,
        map_path       = C.MAP_PATH,
        lat_col        = C.LAT_COL,
        lon_col        = C.LON_COL,
        target_mode    = C.TARGET_MODE,
        L_lo           = C.L_LO,
        L_hi           = C.L_HI,
        q_lo           = C.Q_LO,
        q_hi           = C.Q_HI,
        rank_method    = C.RANK_METHOD,
        only_compress  = C.ONLY_COMPRESS,
    )

    run(cfg)