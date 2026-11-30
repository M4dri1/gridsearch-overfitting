"""Carregamento e divisão do dataset Breast Cancer Wisconsin (Diagnostic)."""
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split

from .config import RANDOM_STATE, TEST_SIZE


def load_data():
    """Retorna X (DataFrame), y (Series) e os nomes das classes."""
    ds = load_breast_cancer(as_frame=True)
    X, y = ds.data, ds.target  # 0 = maligno, 1 = benigno
    return X, y, list(ds.target_names)


def split_data(X, y):
    """Divisão estratificada treino/teste. O teste não participa da seleção de hiperparâmetros, só do relato final."""
    return train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE
    )


def describe(X, y, target_names):
    counts = y.value_counts().sort_index()
    return pd.DataFrame(
        {
            "classe": [target_names[i] for i in counts.index],
            "amostras": counts.values,
            "proporcao": (counts.values / len(y)).round(3),
        }
    )
