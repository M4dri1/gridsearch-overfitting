"""Configurações globais do projeto."""
from pathlib import Path

RANDOM_STATE = 42          # semente para reprodutibilidade
TEST_SIZE = 0.25           # fração do conjunto de teste (hold-out)
CV_FOLDS = 5               # nº de folds da validação cruzada interna
OUTER_FOLDS = 5            # nº de folds externos na validação cruzada aninhada
SCORING = "accuracy"       # métrica otimizada pelo GridSearchCV
N_JOBS = -1                # usa todos os núcleos disponíveis

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"
FIG_DIR = RESULTS_DIR / "figures"
TABLE_DIR = RESULTS_DIR / "tables"

for d in (FIG_DIR, TABLE_DIR):
    d.mkdir(parents=True, exist_ok=True)
