"""Executa todos os experimentos do projeto.

Uso:
    python main.py            # todos os experimentos
    python main.py --rapido   # pula a validação cruzada aninhada (mais lenta)
"""
import argparse
import json
import time
import warnings

import pandas as pd

# O scikit-learn >= 1.8 marca o parâmetro `penalty` da LogisticRegression como
# obsoleto (continua funcionando). Mantemos `penalty` para compatibilidade com
# versões anteriores e silenciamos o aviso.
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", message=".*penalty.*")

from src import experiments as E
from src.config import RESULTS_DIR, TABLE_DIR
from src.data import describe, load_data, split_data

pd.set_option("display.width", 160)
pd.set_option("display.max_columns", 20)


def titulo(txt):
    print("\n" + "=" * 78 + f"\n{txt}\n" + "=" * 78)


def main(rapido=False):
    t0 = time.perf_counter()
    X, y, names = load_data()
    X_tr, X_te, y_tr, y_te = split_data(X, y)

    titulo("Dataset: Breast Cancer Wisconsin (Diagnostic)")
    print(f"{X.shape[0]} amostras, {X.shape[1]} atributos | "
          f"treino={len(X_tr)} teste={len(X_te)}")
    print(describe(X, y, names).to_string(index=False))

    titulo("E1/E2 - Linha de base (overfitting) vs. GridSearchCV")
    df_main, searches = E.run_baseline_vs_grid(X_tr, X_te, y_tr, y_te)
    cols = ["modelo", "acc_treino_baseline", "acc_teste_baseline", "gap_baseline",
            "acc_treino_otimizado", "cv_otimizado", "acc_teste_otimizado",
            "gap_otimizado", "f1_teste_otimizado", "roc_auc_teste_otimizado",
            "combinacoes", "tempo_s"]
    print(df_main[cols].round(4).to_string(index=False))
    for _, r in df_main.iterrows():
        print(f"  {r['modelo']:<20} {r['melhores_params']}")

    titulo("E3 - Curvas de validação")
    vc = E.run_validation_curves(X_tr, y_tr)
    for k, d in vc.items():
        b = d.loc[d["validacao_media"].idxmax()]
        print(f"  {k}: melhor parâmetro={b['parametro']:.4g} "
              f"(treino={b['treino_media']:.4f}, validação={b['validacao_media']:.4f})")

    titulo("E4 - Mapa de calor C x gamma (SVM)")
    pivot = E.run_svm_heatmap(searches["SVM (RBF)"])
    print(pivot.round(4).to_string())

    titulo("E5 - Curvas de aprendizado")
    lc = E.run_learning_curves(X_tr, y_tr, searches["Árvore de Decisão"].best_estimator_)
    print(lc.round(4).to_string(index=False))

    titulo("E7 - GridSearchCV vs. RandomizedSearchCV")
    times = dict(zip(df_main["modelo"], df_main["tempo_s"]))
    gr = E.run_grid_vs_random(X_tr, X_te, y_tr, y_te, searches, times)
    print(gr.round(4).to_string(index=False))

    nested = None
    if not rapido:
        titulo("E6 - Validação cruzada aninhada (5x5)")
        nested = E.run_nested_cv(X, y)
        print(nested.round(4).to_string(index=False))

    best_name = df_main.loc[df_main["cv_otimizado"].idxmax(), "modelo"]
    cm = E.confusion(searches[best_name].best_estimator_, X_te, y_te)
    titulo(f"Matriz de confusão no teste - melhor modelo na CV: {best_name}")
    print(pd.DataFrame(cm, index=[f"real_{n}" for n in names],
                       columns=[f"pred_{n}" for n in names]))
    pd.DataFrame(cm, index=names, columns=names).to_csv(
        TABLE_DIR / "matriz_confusao_melhor.csv")

    resumo = {
        "dataset": {"amostras": int(X.shape[0]), "atributos": int(X.shape[1]),
                    "treino": len(X_tr), "teste": len(X_te)},
        "melhor_modelo_cv": best_name,
        "matriz_confusao": cm.tolist(),
        "baseline_vs_grid": df_main.to_dict(orient="records"),
        "grid_vs_random": gr.to_dict(orient="records"),
        "curvas_aprendizado": lc.to_dict(orient="records"),
        "cv_aninhada": None if nested is None else nested.to_dict(orient="records"),
        "tempo_total_s": time.perf_counter() - t0,
    }
    with open(RESULTS_DIR / "resumo.json", "w", encoding="utf-8") as f:
        json.dump(resumo, f, ensure_ascii=False, indent=2, default=str)
    print(f"\nConcluído em {resumo['tempo_total_s']:.1f}s. "
          f"Resultados em {RESULTS_DIR}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--rapido", action="store_true",
                    help="pula a validação cruzada aninhada")
    main(**{"rapido": ap.parse_args().rapido})
