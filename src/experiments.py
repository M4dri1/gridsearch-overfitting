"""Experimentos: overfitting, GridSearchCV, curvas e validação cruzada aninhada."""
import time

import numpy as np
import pandas as pd
from scipy.stats import loguniform, randint
from sklearn.base import clone
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, get_scorer
from sklearn.model_selection import (
    GridSearchCV,
    RandomizedSearchCV,
    StratifiedKFold,
    cross_val_score,
    learning_curve,
    validation_curve,
)
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier

from . import plots
from .config import CV_FOLDS, N_JOBS, OUTER_FOLDS, RANDOM_STATE, SCORING, TABLE_DIR
from .models import get_models, get_overfit_baselines, make_pipeline


def inner_cv():
    return StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)


def evaluate(est, X_tr, y_tr, X_te, y_te):
    """Métricas de treino e teste de um estimador já ajustado."""
    acc_tr = accuracy_score(y_tr, est.predict(X_tr))
    y_pred = est.predict(X_te)
    acc_te = accuracy_score(y_te, y_pred)
    return {
        "acc_treino": acc_tr,
        "acc_teste": acc_te,
        "gap": acc_tr - acc_te,
        "f1_teste": f1_score(y_te, y_pred),
        "roc_auc_teste": get_scorer("roc_auc")(est, X_te, y_te),
    }


def _n_combinations(grid):
    return int(np.prod([len(v) for v in grid.values()]))


def _fmt_params(params):
    out = {}
    for k, v in params.items():
        k = k.replace("clf__", "")
        if isinstance(v, float):
            v = float(f"{v:.4g}")
        out[k] = v
    return out


# --------------------------------------------------------------------------- #
# E1 + E2: linha de base com overfitting vs. GridSearchCV
# --------------------------------------------------------------------------- #
def run_baseline_vs_grid(X_tr, X_te, y_tr, y_te):
    rows, searches = [], {}
    baselines = get_overfit_baselines()
    for name, (pipe, grid) in get_models().items():
        # Linha de base
        base = clone(baselines[name]).fit(X_tr, y_tr)
        cv_base = cross_val_score(clone(baselines[name]), X_tr, y_tr,
                                  cv=inner_cv(), scoring=SCORING, n_jobs=N_JOBS)
        m_base = evaluate(base, X_tr, y_tr, X_te, y_te)

        # GridSearchCV
        gs = GridSearchCV(pipe, grid, cv=inner_cv(), scoring=SCORING,
                          n_jobs=N_JOBS, refit=True, return_train_score=True)
        t0 = time.perf_counter()
        gs.fit(X_tr, y_tr)
        elapsed = time.perf_counter() - t0
        m_opt = evaluate(gs.best_estimator_, X_tr, y_tr, X_te, y_te)
        searches[name] = gs

        bi = gs.best_index_
        rows.append(
            {
                "modelo": name,
                "acc_treino_baseline": m_base["acc_treino"],
                "cv_baseline": cv_base.mean(),
                "acc_teste_baseline": m_base["acc_teste"],
                "gap_baseline": m_base["gap"],
                "acc_treino_otimizado": m_opt["acc_treino"],
                "cv_otimizado": gs.best_score_,
                "cv_otimizado_dp": gs.cv_results_["std_test_score"][bi],
                "acc_teste_otimizado": m_opt["acc_teste"],
                "gap_otimizado": m_opt["gap"],
                "f1_teste_otimizado": m_opt["f1_teste"],
                "roc_auc_teste_otimizado": m_opt["roc_auc_teste"],
                "f1_teste_baseline": m_base["f1_teste"],
                "roc_auc_teste_baseline": m_base["roc_auc_teste"],
                "combinacoes": _n_combinations(grid),
                "ajustes_totais": _n_combinations(grid) * CV_FOLDS + 1,
                "tempo_s": elapsed,
                "melhores_params": _fmt_params(gs.best_params_),
            }
        )
    df = pd.DataFrame(rows)
    df.to_csv(TABLE_DIR / "baseline_vs_gridsearch.csv", index=False)
    plots.plot_overfit_gap(df)
    return df, searches


# --------------------------------------------------------------------------- #
# E3: curvas de validação (viés × variância em função de um hiperparâmetro)
# --------------------------------------------------------------------------- #
def run_validation_curves(X_tr, y_tr):
    specs = [
        ("dt", make_pipeline(DecisionTreeClassifier(random_state=RANDOM_STATE)),
         "clf__max_depth", list(range(1, 16)), "max_depth",
         "Árvore de Decisão: profundidade", False),
        ("knn", make_pipeline(KNeighborsClassifier()),
         "clf__n_neighbors", [1, 2, 3, 5, 7, 9, 11, 15, 21, 31, 51, 75, 101],
         "n_neighbors (k)", "KNN: número de vizinhos", False),
        ("svm", make_pipeline(SVC(C=10, random_state=RANDOM_STATE)),
         "clf__gamma", np.logspace(-4, 2, 13), "gamma (escala log)",
         "SVM RBF: gamma (C = 10)", True),
    ]
    out, files = {}, ["03_curva_validacao_arvore.png",
                      "04_curva_validacao_knn.png",
                      "05_curva_validacao_svm.png"]
    for (key, pipe, pname, prange, plabel, title, log), fname in zip(specs, files):
        tr, va = validation_curve(pipe, X_tr, y_tr, param_name=pname,
                                  param_range=prange, cv=inner_cv(),
                                  scoring=SCORING, n_jobs=N_JOBS)
        best = int(np.argmax(va.mean(1)))
        plots.plot_validation_curve(np.array(prange), tr, va, plabel, title,
                                    fname, log=log, best=best)
        out[key] = pd.DataFrame({
            "parametro": prange, "treino_media": tr.mean(1),
            "validacao_media": va.mean(1), "validacao_dp": va.std(1),
        })
        out[key].to_csv(TABLE_DIR / f"curva_validacao_{key}.csv", index=False)
    return out


# --------------------------------------------------------------------------- #
# E4: mapa de calor da grade C × gamma do SVM
# --------------------------------------------------------------------------- #
def run_svm_heatmap(gs_svm):
    res = pd.DataFrame(gs_svm.cv_results_)
    pivot = res.pivot_table(index="param_clf__gamma", columns="param_clf__C",
                            values="mean_test_score")
    pivot.to_csv(TABLE_DIR / "svm_grade_C_gamma.csv")
    m = pivot.values
    # destaca a combinação efetivamente escolhida pelo GridSearchCV
    # (em empates, o GridSearchCV fica com a primeira na ordem da grade)
    bp = gs_svm.best_params_
    best = (list(pivot.index).index(bp["clf__gamma"]),
            list(pivot.columns).index(bp["clf__C"]))
    fmt = lambda v: f"{v:g}"
    plots.plot_heatmap(m, [fmt(c) for c in pivot.columns],
                       [fmt(g) for g in pivot.index], "C", "gamma",
                       "SVM RBF — acurácia média na grade do GridSearchCV",
                       "02_heatmap_svm.png", best=best)
    return pivot


# --------------------------------------------------------------------------- #
# E5: curvas de aprendizado (árvore sem ajuste vs. ajustada)
# --------------------------------------------------------------------------- #
def run_learning_curves(X_tr, y_tr, best_tree):
    sizes = np.linspace(0.1, 1.0, 8)
    curves, rows = [], []
    for title, est in (
        ("Árvore sem ajuste (max_depth=None)",
         make_pipeline(DecisionTreeClassifier(random_state=RANDOM_STATE))),
        ("Árvore otimizada (GridSearchCV)", clone(best_tree)),
    ):
        n, tr, va = learning_curve(est, X_tr, y_tr, train_sizes=sizes,
                                   cv=inner_cv(), scoring=SCORING, n_jobs=N_JOBS,
                                   shuffle=True, random_state=RANDOM_STATE)
        curves.append((title, n, tr, va))
        rows.append({"modelo": title, "n_final": int(n[-1]),
                     "treino_final": tr.mean(1)[-1],
                     "validacao_final": va.mean(1)[-1],
                     "gap_final": tr.mean(1)[-1] - va.mean(1)[-1]})
    plots.plot_learning_curves(curves)
    df = pd.DataFrame(rows)
    df.to_csv(TABLE_DIR / "curvas_aprendizado.csv", index=False)
    return df


# --------------------------------------------------------------------------- #
# E6: validação cruzada aninhada (estimativa não enviesada)
# --------------------------------------------------------------------------- #
def run_nested_cv(X, y):
    outer = StratifiedKFold(n_splits=OUTER_FOLDS, shuffle=True,
                            random_state=RANDOM_STATE + 1)
    rows = []
    for name, (pipe, grid) in get_models().items():
        # best_score_ obtido com TODO o dataset (seleção e avaliação nos mesmos dados)
        gs_full = GridSearchCV(pipe, grid, cv=inner_cv(), scoring=SCORING,
                               n_jobs=N_JOBS).fit(X, y)
        gs_inner = GridSearchCV(pipe, grid, cv=inner_cv(), scoring=SCORING,
                                n_jobs=N_JOBS)
        nested = cross_val_score(gs_inner, X, y, cv=outer, scoring=SCORING)
        rows.append({
            "modelo": name,
            "best_score_nao_aninhado": gs_full.best_score_,
            "cv_aninhada_media": nested.mean(),
            "cv_aninhada_dp": nested.std(),
            "vies_otimista": gs_full.best_score_ - nested.mean(),
        })
    df = pd.DataFrame(rows)
    df.to_csv(TABLE_DIR / "cv_aninhada.csv", index=False)
    plots.plot_nested(df)
    return df


# --------------------------------------------------------------------------- #
# E7: GridSearchCV vs. RandomizedSearchCV
# --------------------------------------------------------------------------- #
def run_grid_vs_random(X_tr, X_te, y_tr, y_te, searches, grid_times, n_iter=20):
    models = get_models()
    dists = {
        "Árvore de Decisão": {
            "clf__max_depth": [2, 3, 4, 5, 6, 8, 10, None],
            "clf__min_samples_leaf": randint(1, 21),
            "clf__criterion": ["gini", "entropy"],
            "clf__ccp_alpha": [0.0, 0.005, 0.01, 0.02],
        },
        "SVM (RBF)": {"clf__C": loguniform(1e-2, 1e3),
                      "clf__gamma": loguniform(1e-4, 1e1)},
        "Random Forest": {
            "clf__n_estimators": randint(100, 301),
            "clf__max_depth": [3, 5, 8, None],
            "clf__min_samples_leaf": randint(1, 6),
            "clf__max_features": ["sqrt", 0.5],
        },
    }
    rows = []
    for name, dist in dists.items():
        gs = searches[name]
        rows.append({"modelo": name, "metodo": "GridSearchCV",
                     "configuracoes": len(gs.cv_results_["params"]),
                     "cv": gs.best_score_,
                     "acc_teste": accuracy_score(y_te, gs.predict(X_te)),
                     "tempo_s": grid_times[name]})
        rs = RandomizedSearchCV(models[name][0], dist, n_iter=n_iter,
                                cv=inner_cv(), scoring=SCORING, n_jobs=N_JOBS,
                                random_state=RANDOM_STATE)
        t0 = time.perf_counter()
        rs.fit(X_tr, y_tr)
        el = time.perf_counter() - t0
        rows.append({"modelo": name, "metodo": "RandomizedSearchCV",
                     "configuracoes": n_iter, "cv": rs.best_score_,
                     "acc_teste": accuracy_score(y_te, rs.predict(X_te)),
                     "tempo_s": el})
    df = pd.DataFrame(rows)
    df.to_csv(TABLE_DIR / "grid_vs_random.csv", index=False)
    plots.plot_grid_vs_random(df)
    return df


def confusion(est, X_te, y_te):
    return confusion_matrix(y_te, est.predict(X_te))
