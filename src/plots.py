"""Funções de visualização (matplotlib), com estilo consistente entre as figuras."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .config import FIG_DIR

# Paleta categórica (ordem fixa): treino = azul, validação/teste = laranja
C_TRAIN = "#257de0"
C_VALID = "#f47230"
C_THIRD = "#00b894"
TEXT = "#191919"
TEXT2 = "#666666"
GRID = "#e5e5e5"

plt.rcParams.update(
    {
        "figure.dpi": 110,
        "savefig.dpi": 200,
        "font.size": 10,
        "axes.edgecolor": "#bbbbbb",
        "axes.labelcolor": TEXT,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "xtick.color": TEXT2,
        "ytick.color": TEXT2,
        "legend.frameon": False,
        "lines.linewidth": 2,
    }
)


def _save(fig, name):
    path = FIG_DIR / name
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


def plot_overfit_gap(df, name="01_baseline_vs_otimizado.png"):
    """Barras agrupadas: gap treino-teste da linha de base vs. modelo otimizado."""
    models = df["modelo"].tolist()
    x = np.arange(len(models))
    w = 0.38
    fig, ax = plt.subplots(figsize=(8, 4))
    b1 = ax.bar(x - w / 2 - 0.01, df["gap_baseline"] * 100, w, color=C_VALID,
                label="Linha de base (sem ajuste)")
    b2 = ax.bar(x + w / 2 + 0.01, df["gap_otimizado"] * 100, w, color=C_TRAIN,
                label="Otimizado (GridSearchCV)")
    for bars in (b1, b2):
        for b in bars:
            h = b.get_height()
            ax.annotate(f"{0.0 if abs(h) < 0.05 else h:.1f}",(b.get_x() + b.get_width() / 2,
                        b.get_height()), ha="center", va="bottom", fontsize=8,
                        color=TEXT2, xytext=(0, 2), textcoords="offset points")
    ax.set_xticks(x, models)
    ax.set_ylabel("Gap acurácia treino − teste (p.p.)")
    ax.set_title("Lacuna de generalização antes e depois da otimização")
    ax.axhline(0, color="#999999", linewidth=0.8)
    ax.legend(loc="upper right")
    ax.grid(axis="x", visible=False)
    return _save(fig, name)


def plot_validation_curve(param_range, train_scores, valid_scores, param_label,
                          title, name, log=False, best=None, xticklabels=None):
    tr_m, tr_s = train_scores.mean(1), train_scores.std(1)
    va_m, va_s = valid_scores.mean(1), valid_scores.std(1)
    xs = np.arange(len(param_range)) if xticklabels is not None else param_range
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    ax.plot(xs, tr_m, "-o", color=C_TRAIN, ms=4, label="Treino")
    ax.fill_between(xs, tr_m - tr_s, tr_m + tr_s, color=C_TRAIN, alpha=0.15, lw=0)
    ax.plot(xs, va_m, "-o", color=C_VALID, ms=4, label="Validação (CV 5-fold)")
    ax.fill_between(xs, va_m - va_s, va_m + va_s, color=C_VALID, alpha=0.15, lw=0)
    if log:
        ax.set_xscale("log")
    if xticklabels is not None:
        ax.set_xticks(xs, xticklabels)
    if best is not None:
        bx = xs[best] if xticklabels is not None else param_range[best]
        ax.axvline(bx, color="#999999", ls="--", lw=1)
        ax.annotate("melhor valor na\nvalidação", (bx, ax.get_ylim()[0]),
                    xytext=(4, 6), textcoords="offset points", fontsize=8,
                    color=TEXT2)
    ax.set_xlabel(param_label)
    ax.set_ylabel("Acurácia")
    ax.set_title(title)
    ax.legend(loc="lower right" if not log else "best")
    return _save(fig, name)


def plot_heatmap(matrix, xlabels, ylabels, xlabel, ylabel, title, name, best=None):
    fig, ax = plt.subplots(figsize=(6, 4.6))
    im = ax.imshow(matrix, cmap="Blues", aspect="auto", origin="lower")
    ax.set_xticks(range(len(xlabels)), xlabels)
    ax.set_yticks(range(len(ylabels)), ylabels)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(False)
    vmin, vmax = np.nanmin(matrix), np.nanmax(matrix)
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            v = matrix[i, j]
            dark = (v - vmin) / (vmax - vmin + 1e-12) > 0.55
            ax.text(j, i, f"{v:.3f}", ha="center", va="center", fontsize=7.5,
                    color="white" if dark else TEXT)
    if best is not None:
        i, j = best
        ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False,
                                   edgecolor=C_VALID, lw=2.5))
    cb = fig.colorbar(im, ax=ax)
    cb.set_label("Acurácia média (CV)")
    cb.outline.set_visible(False)
    return _save(fig, name)


def plot_learning_curves(curves, name="06_curvas_aprendizado.png"):
    """curves: lista de (titulo, sizes, train_scores, valid_scores)."""
    fig, axes = plt.subplots(1, len(curves), figsize=(10, 3.6), sharey=True)
    for ax, (title, sizes, tr, va) in zip(axes, curves):
        for scores, color, label in ((tr, C_TRAIN, "Treino"),
                                     (va, C_VALID, "Validação (CV 5-fold)")):
            m, s = scores.mean(1), scores.std(1)
            ax.plot(sizes, m, "-o", color=color, ms=4, label=label)
            ax.fill_between(sizes, m - s, m + s, color=color, alpha=0.15, lw=0)
        ax.set_title(title)
        ax.set_xlabel("Nº de amostras de treino")
    axes[0].set_ylabel("Acurácia")
    axes[0].legend(loc="lower right")
    return _save(fig, name)


def plot_nested(df, name="07_cv_aninhada.png"):
    models = df["modelo"].tolist()
    x = np.arange(len(models))
    w = 0.38
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(x - w / 2 - 0.01, df["best_score_nao_aninhado"], w, color=C_TRAIN,
           label="best_score_ (CV não aninhada)")
    ax.bar(x + w / 2 + 0.01, df["cv_aninhada_media"], w, color=C_VALID,
           yerr=df["cv_aninhada_dp"], capsize=3, ecolor="#555555",
           label="CV aninhada (média ± dp)")
    ax.set_xticks(x, models)
    lo = min(df["cv_aninhada_media"].min() - df["cv_aninhada_dp"].max(), 0.9)
    ax.set_ylim(lo - 0.01, 1.0)
    ax.set_ylabel("Acurácia")
    ax.set_title("Estimativa otimista (não aninhada) vs. CV aninhada")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2)
    ax.grid(axis="x", visible=False)
    return _save(fig, name)


def plot_grid_vs_random(df, name="08_grid_vs_random.png"):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
    models = df["modelo"].unique().tolist()
    x = np.arange(len(models))
    w = 0.38
    for ax, col, ylabel in ((axes[0], "acc_teste", "Acurácia no teste"),
                            (axes[1], "tempo_s", "Tempo de busca (s)")):
        g = df[df["metodo"] == "GridSearchCV"].set_index("modelo").loc[models]
        r = df[df["metodo"] == "RandomizedSearchCV"].set_index("modelo").loc[models]
        ax.bar(x - w / 2 - 0.01, g[col], w, color=C_TRAIN, label="GridSearchCV")
        ax.bar(x + w / 2 + 0.01, r[col], w, color=C_THIRD,
               label="RandomizedSearchCV (n_iter=20)")
        ax.set_xticks(x, models, rotation=15)
        ax.set_ylabel(ylabel)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylim(0.85, 1.0)
    axes[0].set_title("Desempenho")
    axes[1].set_title("Custo computacional")
    axes[1].legend(loc="upper left")
    return _save(fig, name)
