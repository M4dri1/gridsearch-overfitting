"""Modelos e grades de hiperparâmetros.

Todos os modelos são encapsulados em um Pipeline (padronização + estimador),
de modo que o StandardScaler seja ajustado apenas nos folds de treino de cada
iteração da validação cruzada, evitando vazamento de dados (data leakage).
"""
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from .config import RANDOM_STATE


def make_pipeline(estimator):
    return Pipeline([("scaler", StandardScaler()), ("clf", estimator)])


def get_models():
    """Retorna {nome: (pipeline, grade de hiperparâmetros)}."""
    return {
        "Árvore de Decisão": (
            make_pipeline(DecisionTreeClassifier(random_state=RANDOM_STATE)),
            {
                "clf__max_depth": [2, 3, 4, 5, 6, 8, 10, None],
                "clf__min_samples_leaf": [1, 2, 5, 10, 20],
                "clf__criterion": ["gini", "entropy"],
                "clf__ccp_alpha": [0.0, 0.005, 0.01, 0.02],
            },
        ),
        "KNN": (
            make_pipeline(KNeighborsClassifier()),
            {
                "clf__n_neighbors": [1, 3, 5, 7, 9, 11, 15, 21, 31],
                "clf__weights": ["uniform", "distance"],
                "clf__p": [1, 2],
            },
        ),
        "SVM (RBF)": (
            make_pipeline(SVC(kernel="rbf", random_state=RANDOM_STATE)),
            {
                "clf__C": np.logspace(-2, 3, 6).tolist(),
                "clf__gamma": np.logspace(-4, 1, 6).tolist(),
            },
        ),
        "Regressão Logística": (
            make_pipeline(
                LogisticRegression(max_iter=5000, solver="liblinear",
                                   random_state=RANDOM_STATE)
            ),
            {
                "clf__C": np.logspace(-3, 3, 7).tolist(),
                "clf__penalty": ["l1", "l2"],
            },
        ),
        "Random Forest": (
            make_pipeline(RandomForestClassifier(random_state=RANDOM_STATE)),
            {
                "clf__n_estimators": [100, 300],
                "clf__max_depth": [3, 5, 8, None],
                "clf__min_samples_leaf": [1, 3, 5],
                "clf__max_features": ["sqrt", 0.5],
            },
        ),
    }


def get_overfit_baselines():
    """Configurações propositalmente propensas a overfitting, usadas como linha de base."""
    return {
        "Árvore de Decisão": make_pipeline(
            DecisionTreeClassifier(random_state=RANDOM_STATE)  # sem limite de profundidade
        ),
        "KNN": make_pipeline(KNeighborsClassifier(n_neighbors=1)),
        "SVM (RBF)": make_pipeline(SVC(C=1000, gamma=10, random_state=RANDOM_STATE)),
        "Regressão Logística": make_pipeline(
            LogisticRegression(C=1e4, max_iter=20000, random_state=RANDOM_STATE)
        ),
        "Random Forest": make_pipeline(
            RandomForestClassifier(random_state=RANDOM_STATE)  # padrão: árvores completas
        ),
    }
