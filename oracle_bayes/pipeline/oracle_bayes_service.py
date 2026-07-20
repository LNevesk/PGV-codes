# pipeline/oracle_bayes_service.py

import os
import time
import numpy as np
import pandas as pd
from multiprocessing import Pool, cpu_count

# CONFIGURAÇÃO PARA USAR MAIS THREADS DO NUMPY
os.environ["OMP_NUM_THREADS"] = "4"
os.environ["MKL_NUM_THREADS"] = "4"
os.environ["OPENBLAS_NUM_THREADS"] = "4"


def _normalize_prior(prior_probs: np.ndarray) -> np.ndarray:
    """Normaliza o vetor de probabilidades a somar 1 e valida finitude/positividade."""
    prior_probs = np.asarray(prior_probs, dtype=float)
    s = prior_probs.sum()
    if not np.isfinite(s) or s <= 0:
        raise ValueError("prior_probs inválido: soma não finita ou <= 0.")
    return prior_probs / s


def compute_oracle_bayes_vectorized(
    theta_hat: np.ndarray,
    sigma_squared: np.ndarray,
    k_values: np.ndarray,
    prior_probs: np.ndarray,
    k_adjust: float = 1.0,
    eps: float = 1e-9,
    use_logspace: bool = True,
) -> np.ndarray:
    """
    Estima o Oracle Bayes para um batch (vetores) usando suporte discreto k_values.

    Parâmetros
    ----------
    theta_hat : array-like de shape (n,)
        Estimativas de média (por linha do batch).
    sigma_squared : array-like de shape (n,)
        Variâncias (por linha do batch).
    k_values : array-like de shape (K,)
        Suporte discreto do prior.
    prior_probs : array-like de shape (K,)
        Probabilidades a priori sobre k_values (será normalizado).
    k_adjust : float
        Fator multiplicativo aplicado em sigma_squared (shrink/expand).
    eps : float
        Epsilon numérico para estabilidade.
    use_logspace : bool
        Se True, avalia em espaço logarítmico (recomendado).

    Retorno
    -------
    np.ndarray shape (n,)
        Estimativas Oracle Bayes para cada linha do batch.
    """
    # -> arrays 1D float64
    theta = np.asarray(theta_hat, dtype=float)
    sig2 = np.asarray(sigma_squared, dtype=float) * k_adjust
    K = np.asarray(k_values, dtype=float).ravel()
    p = _normalize_prior(np.asarray(prior_probs, dtype=float).ravel())

    if K.ndim != 1 or p.ndim != 1 or K.shape[0] != p.shape[0]:
        raise ValueError("Dimensões incompatíveis: k_values e prior_probs devem ter mesmo tamanho.")

    # Evitar variâncias não positivas/não finitas
    sig2 = np.clip(sig2, eps, None)

    # Broadcasting: (n,1) com (1,K)
    t = theta[:, None]         # (n,1)
    s2 = sig2[:, None]         # (n,1)
    K_row = K[None, :]         # (1,K)
    p_row = p[None, :]         # (1,K)

    if use_logspace:
        # log-likelihood gaussiano
        log_like = -0.5 * np.log(2.0 * np.pi * s2) - 0.5 * ((t - K_row) ** 2) / s2
        log_prior = np.log(np.clip(p_row, eps, None))
        log_post_unnorm = log_like + log_prior

        # normaliza linha a linha com log-sum-exp
        m = np.max(log_post_unnorm, axis=1, keepdims=True)
        stabilized = log_post_unnorm - m
        post = np.exp(stabilized)
        post_sum = post.sum(axis=1, keepdims=True)
        post = post / np.clip(post_sum, eps, None)
    else:
        # caminho em espaço normal (menos estável numericamente)
        likelihoods = (1.0 / np.sqrt(2.0 * np.pi * s2)) * np.exp(-0.5 * ((t - K_row) ** 2) / s2)
        unnorm = likelihoods * p_row
        denom = unnorm.sum(axis=1, keepdims=True)
        denom = np.where(np.isfinite(denom) & (denom > 0), denom, eps)
        post = unnorm / denom

    # E[theta | dados] = sum_k posterior(k) * k
    est = (post * K_row).sum(axis=1)
    return est


def _process_chunk(args):
    """
    Processa um chunk individualmente (função auxiliar para paralelização).
    """
    (start_idx, end_idx, df_subset, theta_hat_col, sigma_squared_col, 
     K, prior, k_adjust, pasta_chunk, chunk_size) = args
    
    batch_df = df_subset.copy()
    
    # Extrai colunas
    theta_hat = batch_df[theta_hat_col].to_numpy(dtype=float, copy=False)
    sigma_sq = batch_df[sigma_squared_col].to_numpy(dtype=float, copy=False)
    
    # Máscara de linhas válidas
    valid = np.isfinite(theta_hat) & np.isfinite(sigma_sq) & (sigma_sq > 0)
    
    # Inicializa com NaN
    oracle_values = np.full(batch_df.shape[0], np.nan, dtype=float)
    
    if valid.any():
        oracle_values[valid] = compute_oracle_bayes_vectorized(
            theta_hat=theta_hat[valid],
            sigma_squared=sigma_sq[valid],
            k_values=K,
            prior_probs=prior,
            k_adjust=k_adjust,
        )
    
    # Adiciona coluna ao batch_df
    batch_df['oracle_bayes'] = oracle_values
    
    # Salva o chunk
    batch_idx = start_idx // chunk_size
    output_filename = os.path.join(pasta_chunk, f"chunk_{batch_idx}.parquet")
    
    # Garante que o diretório existe dentro do worker (evita race condition em NFS/NAS)
    os.makedirs(os.path.dirname(output_filename), exist_ok=True)
    
    # Salva apenas oracle_bayes para economizar espaço (com retry para NAS)
    max_retries = 3
    for attempt in range(max_retries):
        try:
            batch_df[['oracle_bayes']].to_parquet(output_filename, index=False)
            break
        except OSError as e:
            if attempt < max_retries - 1:
                import time as _time
                _time.sleep(0.5 * (attempt + 1))
                os.makedirs(os.path.dirname(output_filename), exist_ok=True)
            else:
                raise
    
    invalid_count = int((~valid).sum())
    return batch_idx, start_idx, end_idx, invalid_count


def apply_oracle_bayes(
    df: pd.DataFrame,
    k_values,
    k_adjust: float = 0.001,
    theta_hat_col: str = "unweighted_average",
    sigma_squared_col: str = "variance_across_vars",
    prior_probs=None,
    chunk_size: int = 100_000,
    pasta_chunk: str | None = None,
    display_progress: bool = True,
    n_workers: int = None,
) -> pd.DataFrame:
    """
    Processa o DataFrame em batches PARALELAMENTE, calcula 'oracle_bayes'
    e RETORNA DataFrame com a coluna oracle_bayes adicionada.
    
    Parâmetros
    ----------
    df : pd.DataFrame
        DataFrame a ser processado
    n_workers : int, optional
        Número de processos paralelos. Se None, usa cpu_count() - 1.
        
    Returns
    -------
    pd.DataFrame
        DataFrame com coluna 'oracle_bayes' adicionada
    """
    if pasta_chunk is None:
        raise ValueError("pasta_chunk é obrigatório.")

    os.makedirs(pasta_chunk, exist_ok=True)

    n_rows = len(df)
    K = np.asarray(k_values, dtype=float).ravel()

    if prior_probs is None:
        prior = np.full(K.shape[0], 1.0 / max(1, K.shape[0]), dtype=float)
    else:
        prior = _normalize_prior(np.asarray(prior_probs, dtype=float).ravel())

    if n_workers is None:
        n_workers = max(1, cpu_count() - 1)
    
    start_time = time.time()

    # Prepara argumentos para cada chunk
    chunks_args = []
    for start_idx in range(0, n_rows, chunk_size):
        end_idx = min(start_idx + chunk_size, n_rows)
        df_subset = df.iloc[start_idx:end_idx]
        
        chunks_args.append((
            start_idx, end_idx, df_subset, theta_hat_col, sigma_squared_col,
            K, prior, k_adjust, pasta_chunk, chunk_size
        ))

    # Processamento paralelo com progresso em tempo real
    if display_progress:
        print(f"Processando {len(chunks_args)} chunks com {n_workers} workers...")
        print(f"AVISO: Se algum chunk travar por >5min, será reportado")
    
    results = []
    last_update_time = time.time()
    
    with Pool(n_workers) as pool:
        # imap_unordered retorna resultados conforme completam (não em ordem)
        iterator = pool.imap_unordered(_process_chunk, chunks_args, chunksize=1)
        
        for i in range(len(chunks_args)):
            try:
                # Timeout de 10 minutos por chunk (para detectar travamentos)
                result = iterator.next(timeout=600)
                results.append(result)
                last_update_time = time.time()
                
                if display_progress:
                    batch_idx, start_idx, end_idx, invalid_count = result
                    progress_pct = ((i + 1) / len(chunks_args)) * 100
                    elapsed = time.time() - start_time
                    eta = (elapsed / (i + 1)) * (len(chunks_args) - i - 1) if i > 0 else 0
                    
                    print(f"[{i+1}/{len(chunks_args)} - {progress_pct:.1f}%] "
                          f"Chunk {batch_idx} ✓ ({end_idx - start_idx:,} linhas, "
                          f"{invalid_count} inválidas) | "
                          f"Tempo: {elapsed:.1f}s | ETA: {eta:.1f}s", 
                          flush=True)
                    
            except TimeoutError:
                print(f"\n⚠️  TIMEOUT! Chunk {i+1} travado há >10min")
                print(f"   Tempo desde última atualização: {time.time() - last_update_time:.1f}s")
                print(f"   Possíveis causas: chunk muito grande, memória insuficiente, ou deadlock")
                print(f"   Abortando processamento...")
                pool.terminate()
                pool.join()
                raise RuntimeError(f"Processamento travado no chunk {i+1}")
    
    # CONSOLIDAÇÃO: Carrega chunks e cria nova coluna
    if display_progress:
        print(f"Consolidando {len(results)} chunks...")
    
    # Cria array para oracle_bayes
    oracle_bayes_values = np.full(n_rows, np.nan, dtype=float)
    
    # Carrega cada chunk e preenche array usando posições conhecidas
    for batch_idx, start_idx, end_idx, invalid_count in results:
        chunk_file = os.path.join(pasta_chunk, f"chunk_{batch_idx}.parquet")
        if os.path.exists(chunk_file):
            try:
                chunk_df = pd.read_parquet(chunk_file)
                
                # Valida tamanho
                expected_size = end_idx - start_idx
                if len(chunk_df) != expected_size:
                    if display_progress:
                        print(f"Aviso: chunk {batch_idx} tem {len(chunk_df)} linhas, esperado {expected_size}")
                    end_idx = start_idx + len(chunk_df)
                
                # Preenche array usando posições
                oracle_bayes_values[start_idx:end_idx] = chunk_df['oracle_bayes'].values
                        
            except Exception as e:
                if display_progress:
                    print(f"Erro ao consolidar chunk {batch_idx}: {e}")
    
    # Cria cópia do DataFrame e adiciona coluna
    df_result = df.copy()
    df_result['oracle_bayes'] = oracle_bayes_values
    
    # Estatísticas finais
    total_valid = pd.notna(oracle_bayes_values).sum()
    total_invalid = sum(r[3] for r in results)
    total_time = time.time() - start_time
    
    if display_progress:
        print(f"Chunks processados: {len(results)}")
        print(f"Valores válidos: {total_valid:,} / {n_rows:,} ({total_valid/n_rows*100:.1f}%)")
        print(f"Linhas com dados inválidos: {total_invalid:,}")
        print(f"Tempo total: {total_time:.2f} segundos")
        print(f"Coluna 'oracle_bayes' adicionada ao DataFrame")
    
    return df_result