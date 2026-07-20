"""
Pipeline module for ITCMD
"""

from .oracle_bayes_main import run_oracle

# Ou exporte tudo explicitamente
__all__ = ['run_oracle']

# Se tiver outros módulos, pode adicionar
# from .config import Config
# from .data_service import read_data
# etc.