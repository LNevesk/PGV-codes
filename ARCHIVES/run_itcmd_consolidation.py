import argparse
import glob
import os
import subprocess
import yaml

parser = argparse.ArgumentParser()
parser.add_argument("--config", default="config_consolidation.yaml")
args = parser.parse_args()

with open(args.config) as f:
    cfg = yaml.safe_load(f)

tipologias = cfg["tipologias"]

base_path = cfg["teoricos_path"]  # atualiza no config também

CIDADES = ['UBERABA']
# for tip in tipologias:
#     arquivos = glob.glob(os.path.join(base_path, tip, "*.parquet"))
#     if arquivos:
#         CIDADES = sorted([os.path.basename(a)[:-8] for a in arquivos])  # só remove .parquet
#         print(f"Cidades descobertas via tipologia '{tip}': {len(CIDADES)}")
#         break

# if not CIDADES:
#     print("Nenhuma cidade encontrada. Verifique o caminho e tipologias no config.")
#     exit(1)

# ── Loop por cidade ──────────────────────────────────────────
erros = []
for i, cidade in enumerate(CIDADES, 1):
    print(f"\n{'='*60}")
    print(f"  [{i}/{len(CIDADES)}] Cidade: {cidade}")
    print(f"{'='*60}")

    result = subprocess.run(
        ["python", "consolidation_simples.py", "--config", args.config, "--cidade", cidade],
        check=False,
    )

    if result.returncode != 0:
        print(f"  ⚠ Erro ao processar {cidade} (returncode={result.returncode})")
        erros.append(cidade)

# ── Resumo ───────────────────────────────────────────────────
print(f"\n{'='*60}")
print(f"✓ Concluído: {len(CIDADES) - len(erros)}/{len(CIDADES)} cidades OK")
if erros:
    print(f"  ⚠ Com erro: {erros}")