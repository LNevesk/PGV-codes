"""
Oracle Bayes por bairro (bairro_cnefe) usando a biblioteca `pipeline`.

Ideia:
  - Para cada bairro, os anúncios daquele bairro fornecem o SUPORTE do prior
    (k_values = preco_m2 dos anúncios).
  - O grid daquele bairro fornece theta_hat (média) e sigma^2 (variância),
    calculados a partir das colunas configuradas abaixo.
  - run_oracle estima oracle_bayes (e shrunk_oracle) em batches, por bairro.

Correção do colapso:
  - sigma^2 = variance_across_vars * k_adjust. Se isso fica grande em relação ao
    espalhamento dos anúncios, a posteriori vira o prior e o oracle colapsa para a
    média dos anúncios (constante por bairro). Para mover a distribuição MANTENDO a
    variação, ancoramos sigma a uma fração do desvio dos anúncios de cada bairro,
    definindo k_adjust por bairro (ver SIGMA_TARGET_FRAC).
"""

import os
import re
import shutil
import numpy as np
import pandas as pd

from pipeline import run_oracle

# ============================ CONFIG ============================
# --- Caminhos de entrada/saída ---
ANUNCIOS_PATH = "ads_uberaba_full_clean_bairro_cnefe.parquet"  # PRIORI -> k_values
GRID_PATH     = "typos/comercial_vertical/adjusted_UBERABA.parquet"                # grid com preços ajustados
OUTPUT_PATH   = "typos/comercial_vertical/adjusted_UBERABA.parquet"         # grid + coluna oracle por bairro
CHUNK_DIR     = "chunks_oracle_uberaba_cv"                   # pasta temporária dos batches
TIPOLOGIA_SELECTED = 'ESCRITORIO'


ORACLE_OUT_COL = "oracle_bayes_bairro"  # nome da coluna final no grid
ORACLE_SOURCE  = "oracle_bayes"          # fonte: "oracle_bayes" ou "shrunk_oracle"

# --- Colunas-chave ---
BAIRRO_COL  = "bairro_cnefe"   # presente nos dois arquivos
KVALUES_COL = "preco_m2"       # coluna dos ANÚNCIOS que vira o suporte do prior

# --- Colunas do GRID usadas para média (theta_hat) e variância (sigma^2) ---
COLUMNS_TO_AVERAGE = [
    "preco_m2_knn1",
    "preco_m2_knn2",
    "preco_m2_knn5",
    "preco_m2_nw",
]



COLUMNS_TO_COMPUTE_VARIANCE = COLUMNS_TO_AVERAGE  # mesmas colunas, em geral

# --- Controle da incerteza (sigma) do oracle ----------------------------------
# O oracle empurra theta_hat em direção aos anúncios. sigma controla o quanto:
#   sigma pequeno  -> "gruda" no anúncio mais próximo: MOVE a distribuição e MANTÉM
#                     a variação (REGIME DESEJADO).
#   sigma grande   -> achata a verossimilhança: colapsa para a média dos anúncios
#                     (valor constante por bairro -> o bug que você viu).
#
# Para não depender da escala bruta de variance_across_vars, ancoramos sigma a uma
# fração do desvio-padrão dos anúncios de cada bairro:
#     sigma_mediano = SIGMA_TARGET_FRAC * std(anuncios_do_bairro)
# e derivamos k_adjust por bairro a partir disso.
SIGMA_TARGET_FRAC = 0.10   # ~0.05-0.15 move mantendo variação; >0.4 começa a colapsar
K_ADJUST_FIXO     = 0.001  # usado só se SIGMA_TARGET_FRAC is None (k_adjust global fixo)
K_ADJUST_CLIP     = (1e-9, 1e6)  # trava de segurança para k_adjust por bairro
# ------------------------------------------------------------------------------

# --- Hiperparâmetros do Oracle Bayes ---
CHUNK_SIZE     = 1000    # tamanho do batch dentro de cada bairro
ENABLE_SHRUNK  = True    # também calcular shrunk_oracle
BALANCE_ORACLE = 0.8     # peso do oracle_bayes na mistura shrunk
N_WORKERS      = None    # paralelismo (None = cpu_count - 1)

# --- Tratamento de bairros sem prior suficiente ---
MIN_ANUNCIOS = 2   # < 2 anúncios no bairro -> resultado fica NaN (sem fallback)
# ================================================================

# colunas que a lib adiciona (usadas p/ preencher NaN em bairros sem prior)
COLS_SAIDA = ["unweighted_average","oracle_bayes"]


def _slug(s: str) -> str:
    """Transforma o nome do bairro em algo seguro para nome de pasta."""
    s = str(s).strip().lower()
    s = re.sub(r"[^a-z0-9]+", "_", s)
    return s.strip("_") or "sem_bairro"


def _k_adjust_bairro(grid_sub: pd.DataFrame, k_values: np.ndarray) -> float:
    """
    Define k_adjust de modo que sigma_mediano = SIGMA_TARGET_FRAC * std(k_values).
    Mantém sigma proporcional ao espalhamento dos anúncios (evita o colapso),
    independentemente da escala bruta de variance_across_vars.
    """
    if SIGMA_TARGET_FRAC is None:
        return K_ADJUST_FIXO

    # variância por ponto EXATAMENTE como a lib computa (pandas .var, ddof=1)
    var2 = grid_sub[COLUMNS_TO_COMPUTE_VARIANCE].var(axis=1).to_numpy(dtype=float)
    med_var2 = np.nanmedian(var2)
    std_k = float(np.std(np.asarray(k_values, dtype=float)))

    # casos degenerados: variância ~0 ou anúncios idênticos -> sigma já ~0 (snap)
    if not np.isfinite(med_var2) or med_var2 <= 1e-12 or std_k <= 0:
        return 1.0

    ka = (SIGMA_TARGET_FRAC * std_k) ** 2 / med_var2
    return float(np.clip(ka, *K_ADJUST_CLIP))


def main():
    # 1) Carrega os dois arquivos (a biblioteca trabalha em pandas)
    anuncios = pd.read_parquet(ANUNCIOS_PATH)
    # 1.5) FILTRO DE TIPOLOGIA
    anuncios = anuncios[anuncios['TIPO_IMOVEL']==TIPOLOGIA_SELECTED]
    grid     = pd.read_parquet(GRID_PATH)
    orig_cols = list(grid.columns)  # colunas originais do grid (preservadas no fim)
    orig_cols = [c for c in grid.columns if c != ORACLE_OUT_COL]
    # 2) Mapa bairro -> vetor de k_values (preço/m2 dos anúncios do bairro)
    kvalues_por_bairro = {
        b: np.sort(g[KVALUES_COL].dropna().to_numpy(dtype=float))
        for b, g in anuncios.groupby(BAIRRO_COL)
    }

    # limpa pasta de chunks de execuções anteriores
    if os.path.isdir(CHUNK_DIR):
        shutil.rmtree(CHUNK_DIR)

    resultados = []
    bairros = grid[BAIRRO_COL].dropna().unique()
    print(f"Total de bairros no grid: {len(bairros)}")

    # 3) Loop por bairro
    for i, bairro in enumerate(bairros, 1):
        grid_sub = grid[grid[BAIRRO_COL] == bairro].reset_index(drop=True)
        k_values = kvalues_por_bairro.get(bairro)

        # menos de MIN_ANUNCIOS anúncios -> mantém o bairro na saída com NaN
        if k_values is None or len(k_values) < MIN_ANUNCIOS:
            n_anun = 0 if k_values is None else len(k_values)
            print(f"[{i}/{len(bairros)}] '{bairro}': {n_anun} anúncio(s) -> NaN")
            for c in COLS_SAIDA:
                grid_sub[c] = np.nan
            resultados.append(grid_sub)
            continue

        # k_adjust ancorado ao espalhamento dos anúncios deste bairro
        k_adjust_b = _k_adjust_bairro(grid_sub, k_values)
        var2_med = grid_sub[COLUMNS_TO_COMPUTE_VARIANCE].var(axis=1).median()
        sigma_med = float(np.sqrt(max(var2_med, 0.0) * k_adjust_b))

        print(f"[{i}/{len(bairros)}] '{bairro}': "
              f"{len(grid_sub):,} pts | {len(k_values):,} k | "
              f"std(anun)={np.std(k_values):.0f} | sigma~{sigma_med:.1f} | "
              f"k_adjust={k_adjust_b:.2e}")

        # 4) Oracle Bayes deste bairro (em batches)
        df_out = run_oracle(
            df1=grid_sub,
            k_values=k_values,
            columns_to_average=COLUMNS_TO_AVERAGE,
            columns_to_compute_variance=COLUMNS_TO_COMPUTE_VARIANCE,
            k_adjust=k_adjust_b,
            chunk_size=CHUNK_SIZE,
            enable_shrunk=ENABLE_SHRUNK,
            balance_oracle=BALANCE_ORACLE,
            n_workers=N_WORKERS,
            pasta_chunk=os.path.join(CHUNK_DIR, _slug(bairro)),
        )
        resultados.append(df_out)

    # 5) Junta todos os bairros, monta a coluna final e salva
    if not resultados:
        raise RuntimeError("Nenhum bairro processado.")

    final = pd.concat(resultados, ignore_index=True)
    # renomeia a estimativa escolhida -> oracle_models_bairro e mantém só o grid + ela
    final[ORACLE_OUT_COL] = final[ORACLE_SOURCE]
    final = final[orig_cols + [ORACLE_OUT_COL]]

    final.to_parquet(OUTPUT_PATH, index=False)
    n_ok = final[ORACLE_OUT_COL].notna().sum()
    print(f"\nSalvo: {OUTPUT_PATH}  ({len(final):,} linhas | "
          f"{n_ok:,} com {ORACLE_OUT_COL}, {len(final) - n_ok:,} NaN)")
    return final


if __name__ == "__main__":
    main()