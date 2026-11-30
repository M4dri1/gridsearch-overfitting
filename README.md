# Otimização de hiperparâmetros e controle de overfitting com GridSearchCV

Projeto prático que investiga como a busca sistemática de hiperparâmetros com
`GridSearchCV` (scikit-learn), combinada com validação cruzada, reduz o
*overfitting* de classificadores e como avaliar o modelo final sem otimismo.
Cinco algoritmos são comparados no dataset **Breast Cancer Wisconsin (Diagnostic)**,
partindo de configurações propositalmente propensas a sobreajuste.

> 📄 O artigo técnico completo está em [`artigo/artigo.pdf`](artigo/artigo.pdf).

## Sumário
- [Objetivos](#objetivos)
- [Tecnologias](#tecnologias)
- [Estrutura do repositório](#estrutura-do-repositório)
- [Como executar](#como-executar)
- [Metodologia](#metodologia)
- [Resultados](#resultados)
- [Conclusões](#conclusões)
- [Referências](#referências)

## Objetivos
1. Mostrar, de forma mensurável, o *overfitting* em modelos sem ajuste (gap entre acurácia de treino e de teste).
2. Aplicar `GridSearchCV` com validação cruzada estratificada para escolher hiperparâmetros que equilibram viés e variância.
3. Visualizar o comportamento dos modelos com curvas de validação, mapa de calor da grade e curvas de aprendizado.
4. Estimar o desempenho de forma não enviesada com **validação cruzada aninhada**.
5. Comparar o custo e o resultado de `GridSearchCV` e `RandomizedSearchCV`.

## Tecnologias
| Ferramenta | Uso |
|---|---|
| Python 3.10+ | linguagem |
| scikit-learn | modelos, `Pipeline`, `GridSearchCV`, `RandomizedSearchCV`, validação cruzada, métricas |
| NumPy / pandas | manipulação de dados e tabelas de resultados |
| SciPy | distribuições para a busca aleatória (`loguniform`, `randint`) |
| Matplotlib | gráficos |
| LaTeX (XeLaTeX) | artigo técnico |

## Estrutura do repositório
```
.
├── main.py                 # executa todos os experimentos
├── requirements.txt
├── src/
│   ├── config.py           # semente, nº de folds, métrica, caminhos
│   ├── data.py             # carregamento e divisão treino/teste
│   ├── models.py           # pipelines, grades de hiperparâmetros e linhas de base
│   ├── experiments.py      # experimentos E1–E7
│   └── plots.py            # gráficos
├── results/
│   ├── figures/            # figuras geradas (PNG)
│   ├── tables/             # tabelas geradas (CSV)
│   ├── resumo.json         # resumo de todos os resultados
│   └── saida_console.txt   # saída completa da última execução
└── artigo/
    ├── artigo.tex          # fonte do artigo
    └── artigo.pdf          # artigo compilado
```

## Como executar
```bash
git clone https://github.com/M4dri1/gridsearch-overfitting.git
cd gridsearch-overfitting
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python main.py                   # todos os experimentos (~6 min em 2 núcleos)
python main.py --rapido          # sem a validação cruzada aninhada (~1 min)
```
Todas as figuras e tabelas são regeneradas em `results/`. A semente fixa
(`RANDOM_STATE = 42`) garante resultados reprodutíveis; apenas os tempos de
execução variam conforme o hardware.

## Metodologia

**Dataset.** Breast Cancer Wisconsin (Diagnostic), disponível em
`sklearn.datasets.load_breast_cancer`: 569 amostras, 30 atributos numéricos
extraídos de imagens de punção aspirativa, 2 classes (212 malignos, 357 benignos).

**Protocolo.**
1. Divisão estratificada **75% treino (426) / 25% teste (143)**. O teste é usado
   **nunca na seleção de hiperparâmetros**, apenas no relato final dos resultados.
2. Cada modelo é um `Pipeline(StandardScaler → classificador)`, de modo que a
   padronização seja ajustada só nos folds de treino de cada iteração (sem vazamento de dados).
3. `GridSearchCV` com `StratifiedKFold(n_splits=5, shuffle=True)`, métrica
   `accuracy`, `refit=True` e `return_train_score=True`.
4. Métricas no teste: acurácia, F1 e ROC-AUC, além do **gap** (acurácia de treino − acurácia de teste) como indicador de *overfitting*.

**Modelos e grades.**

| Modelo | Linha de base (propensa a overfitting) | Hiperparâmetros na grade | Combinações |
|---|---|---|---|
| Árvore de Decisão | `max_depth=None` | `max_depth`, `min_samples_leaf`, `criterion`, `ccp_alpha` | 320 |
| KNN | `n_neighbors=1` | `n_neighbors`, `weights`, `p` | 36 |
| SVM (RBF) | `C=1000`, `gamma=10` | `C`, `gamma` (escala log) | 36 |
| Regressão Logística | `C=10⁴` (quase sem regularização) | `C`, `penalty` (L1/L2) | 14 |
| Random Forest | padrão (árvores completas) | `n_estimators`, `max_depth`, `min_samples_leaf`, `max_features` | 48 |

**Experimentos.**

| ID | Experimento | Pergunta |
|---|---|---|
| E1/E2 | Linha de base × GridSearchCV | Quanto a otimização reduz o gap e melhora o teste? |
| E3 | Curvas de validação | Como um único hiperparâmetro leva de *underfitting* a *overfitting*? |
| E4 | Mapa de calor C × gamma | Como é a "superfície" de desempenho explorada pela grade? |
| E5 | Curvas de aprendizado | O modelo ajustado generaliza melhor com mais dados? |
| E6 | Validação cruzada aninhada (5×5) | O `best_score_` é uma estimativa otimista? |
| E7 | GridSearchCV × RandomizedSearchCV | A busca aleatória chega ao mesmo resultado com menos custo? |

## Resultados

### E1/E2 — Linha de base × GridSearchCV (conjunto de teste)

| Modelo | Acc. treino (base) | Acc. teste (base) | Gap base | Acc. treino (otim.) | CV (otim.) | Acc. teste (otim.) | Gap otim. | F1 teste | ROC-AUC teste |
|---|---|---|---|---|---|---|---|---|---|
| Árvore de Decisão | 1,000 | 0,923 | 7,7 p.p. | 0,967 | 0,944 | 0,951 | 1,6 p.p. | 0,962 | 0,947 |
| KNN | 1,000 | 0,951 | 4,9 p.p. | 0,970 | 0,970 | 0,965 | 0,4 p.p. | 0,973 | 0,993 |
| SVM (RBF) | 1,000 | 0,629 | 37,1 p.p. | 0,979 | 0,974 | 0,979 | 0,0 p.p. | 0,983 | 0,996 |
| **Regressão Logística** | 1,000 | 0,951 | 4,9 p.p. | 0,986 | **0,981** | **0,986** | 0,0 p.p. | **0,989** | **0,997** |
| Random Forest | 1,000 | 0,958 | 4,2 p.p. | 1,000 | 0,963 | 0,958 | 4,2 p.p. | 0,967 | 0,995 |

Melhores hiperparâmetros encontrados:

| Modelo | `best_params_` |
|---|---|
| Árvore de Decisão | `max_depth=4`, `min_samples_leaf=2`, `criterion='entropy'`, `ccp_alpha=0.02` |
| KNN | `n_neighbors=9`, `weights='uniform'`, `p=2` |
| SVM (RBF) | `C=10`, `gamma=0.001` |
| Regressão Logística | `C=0.1`, `penalty='l2'` |
| Random Forest | `n_estimators=100`, `max_depth=None`, `min_samples_leaf=1`, `max_features='sqrt'` |

![Gap treino-teste](results/figures/01_baseline_vs_otimizado.png)

O modelo com melhor acurácia na validação cruzada, a Regressão Logística, errou
2 das 143 amostras de teste (1 tumor maligno classificado como benigno e 1 benigno classificado como maligno).

### E3 — Curvas de validação
| Árvore (`max_depth`) | KNN (`n_neighbors`) | SVM (`gamma`) |
|---|---|---|
| ![](results/figures/03_curva_validacao_arvore.png) | ![](results/figures/04_curva_validacao_knn.png) | ![](results/figures/05_curva_validacao_svm.png) |

- **Árvore:** a partir de `max_depth=8` o treino chega a 100%, mas a validação cai para 92,5%; o pico de validação é em `max_depth=3` (93,9%).
- **KNN:** `k=1` memoriza o treino (100%) e valida 93,7%; `k=9` é o ponto ótimo (97,0%); `k=101` já subajusta (treino 91,7%).
- **SVM:** com `gamma ≥ 1` cada ponto de treino vira uma "ilha" e o modelo passa a prever quase só a classe majoritária (validação ≈ 63%).

### E4 — Grade C × gamma do SVM
![Heatmap SVM](results/figures/02_heatmap_svm.png)

A região de bom desempenho forma uma faixa diagonal: aumentar `C` (menos regularização) exige
reduzir `gamma` (fronteira mais suave). O máximo (0,974) aparece empatado em duas células;
o `GridSearchCV` fica com a primeira na ordem da grade (`C=10`, `gamma=0.001`, destacada).

### E5 — Curvas de aprendizado (Árvore de Decisão)
![Curvas de aprendizado](results/figures/06_curvas_aprendizado.png)

A árvore sem restrições mantém 100% no treino para qualquer tamanho de amostra (memorização);
com o conjunto completo, o gap é de 7,5 p.p. A árvore ajustada reduz o gap para 3,5 p.p. e obtém validação maior (94,4% contra 92,5%).

### E6 — Validação cruzada aninhada
| Modelo | `best_score_` (não aninhada) | CV aninhada (média ± dp) | Viés otimista |
|---|---|---|---|
| Árvore de Decisão | 0,940 | 0,933 ± 0,021 | +0,70 p.p. |
| KNN | 0,968 | 0,972 ± 0,014 | −0,35 p.p. |
| SVM (RBF) | 0,981 | 0,979 ± 0,009 | +0,17 p.p. |
| Regressão Logística | 0,979 | 0,975 ± 0,019 | +0,35 p.p. |
| Random Forest | 0,958 | 0,961 ± 0,004 | −0,35 p.p. |

![CV aninhada](results/figures/07_cv_aninhada.png)

Neste dataset o viés de seleção foi pequeno (sempre menor que um desvio-padrão). O maior viés
ocorreu na árvore, que tem a maior grade (320 combinações), o que é coerente com a literatura:
quanto mais configurações testadas, maior a chance de escolher uma que vai bem na validação por acaso.

### E7 — GridSearchCV × RandomizedSearchCV (`n_iter=20`)
| Modelo | Método | Configurações | CV | Acc. teste | Tempo (s)* |
|---|---|---|---|---|---|
| Árvore de Decisão | Grid | 320 | 0,944 | 0,951 | 9,4 |
| Árvore de Decisão | Random | 20 | 0,944 | 0,951 | 0,5 |
| SVM (RBF) | Grid | 36 | 0,974 | 0,979 | 1,9 |
| SVM (RBF) | Random | 20 | 0,974 | 0,951 | 0,6 |
| Random Forest | Grid | 48 | 0,963 | 0,958 | 39,0 |
| Random Forest | Random | 20 | 0,958 | 0,958 | 14,5 |

\*Tempos medidos em máquina com 2 núcleos; variam conforme o hardware.

![Grid vs Random](results/figures/08_grid_vs_random.png)

## Conclusões
- O `GridSearchCV` reduziu o gap treino-teste em 4 dos 5 modelos (Árvore: 7,7 → 1,6 p.p.; KNN: 4,9 → 0,4; SVM: 37,1 → 0,0; Regressão Logística: 4,9 → 0,0) e aumentou a acurácia de teste em todos esses casos.
- O Random Forest foi a exceção: a busca manteve a configuração padrão, com 100% no treino e 95,8% no teste. Como o *bagging* já controla a variância, acurácia de treino alta não implica perda de generalização; o critério correto é o desempenho na validação.
- Validar com folds estratificados e manter o `StandardScaler` dentro do `Pipeline` evita vazamento de dados; o teste não deve participar da seleção de hiperparâmetros.
- O `best_score_` é levemente otimista; a validação cruzada aninhada dá uma estimativa honesta e mostra a variabilidade entre folds (até ±2,1 p.p.).
- Para grades grandes, o `RandomizedSearchCV` atingiu a mesma acurácia de validação com 6% das avaliações (árvore). Empates entre configurações, porém, podem levar a resultados diferentes no teste (SVM: 0,979 × 0,951, isto é, 4 amostras), lembrando que um teste de 143 amostras tem variância considerável.

## Referências
- BERGSTRA, J.; BENGIO, Y. Random search for hyper-parameter optimization. *Journal of Machine Learning Research*, v. 13, p. 281-305, 2012.
- CAWLEY, G. C.; TALBOT, N. L. C. On over-fitting in model selection and subsequent selection bias in performance evaluation. *Journal of Machine Learning Research*, v. 11, p. 2079-2107, 2010.
- HASTIE, T.; TIBSHIRANI, R.; FRIEDMAN, J. *The elements of statistical learning*. 2. ed. New York: Springer, 2009.
- PEDREGOSA, F. et al. Scikit-learn: machine learning in Python. *Journal of Machine Learning Research*, v. 12, p. 2825-2830, 2011.
- VARMA, S.; SIMON, R. Bias in error estimation when using cross-validation for model selection. *BMC Bioinformatics*, v. 7, n. 91, 2006.
- WOLBERG, W. et al. Breast Cancer Wisconsin (Diagnostic). UCI Machine Learning Repository, 1995. DOI: 10.24432/C5DW2B.

A lista completa está no artigo.

## Licença
Distribuído sob a licença MIT. Veja [`LICENSE`](LICENSE).
