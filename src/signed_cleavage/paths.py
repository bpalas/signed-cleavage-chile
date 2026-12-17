from __future__ import annotations

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
EXPERIMENTS_DIR = REPO_ROOT

RESULTS_DIR = EXPERIMENTS_DIR / "results"
FIGURES_DIR = EXPERIMENTS_DIR / "figures"
CONFIG_DIR = EXPERIMENTS_DIR / "config"

# Artefactos de validación propios (planillas, extracciones, reportes)
GOLD_DIR = EXPERIMENTS_DIR / "gold_standard"
# Gold standard v5 de Bro et al. (no versionado, ver .gitignore)
GOLD_V5_DATA = REPO_ROOT / "gold_standard_v5" / "data"

DATA_DIR = REPO_ROOT / "data"
MART = DATA_DIR / "mart" / "signed_network.parquet"
SAMPLE_EDGES = DATA_DIR / "sample" / "network_sample.csv"

SWARM_RESULTS = RESULTS_DIR / "swarm"
