"""Draw the paper figures from the CSV files in results/.

Usage (after analyze.py, from the repository root):
    python experiments/paper/make_figures.py
Saves PNG (300 dpi) files to experiments/paper/figures/.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
RESULTS, FIGURES = HERE / "results", HERE / "figures"
MODELS = ["LR", "RF", "XGBoost", "LightGBM", "CatBoost"]
NAMES = {"telco": "IBM Telco", "orange": "MLC++ Telecom"}
BLUE, INK, MUTED = "#257de0", "#1f1f1f", "#6b6b6b"
SHORT = ["LR", "RF", "XGB", "LGB", "CB"]
COL_WIDTH = 3.5  # inches, one IEEE column

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.spines.top": False, "axes.spines.right": False,
})


def fig_scores():
    """Per-fold ROC-AUC and PR-AUC of every model (dots) with the mean (bar)."""
    m = pd.read_csv(RESULTS / "metrics_by_fold.csv")
    fig, axes = plt.subplots(2, 2, figsize=(COL_WIDTH, 3.0), sharex=True)
    rng = np.random.default_rng(0)
    for col, ds in enumerate(["telco", "orange"]):
        for row, (metric, label) in enumerate([("roc_auc", "ROC-AUC"), ("pr_auc", "PR-AUC")]):
            ax = axes[row, col]
            for i, model in enumerate(MODELS):
                v = m[(m.dataset == ds) & (m.model == model)][metric]
                ax.scatter(i + rng.uniform(-0.15, 0.15, len(v)), v, s=8, color=BLUE,
                           alpha=0.55, linewidths=0)
                ax.plot([i - 0.28, i + 0.28], [v.mean()] * 2, color=INK, lw=1.5)
            ax.grid(axis="y", color="#e6e6e6", lw=0.5)
            ax.set_axisbelow(True)
            if col == 0:
                ax.set_ylabel(label)
            if row == 0:
                ax.set_title(NAMES[ds])
            ax.set_xticks(range(len(MODELS)), SHORT)
    fig.tight_layout(pad=0.3, h_pad=0.6, w_pad=0.8)
    fig.savefig(FIGURES / "fig1_scores.png", dpi=300)


def tau_matrix(df, ds):
    mat = pd.DataFrame(np.eye(len(MODELS)), index=MODELS, columns=MODELS)
    for _, r in df[df.dataset == ds].iterrows():
        mat.loc[r.model_a, r.model_b] = mat.loc[r.model_b, r.model_a] = r.kendall_tau_mean
    return mat


def fig_agreement():
    """Between-model Kendall tau of SHAP rankings: raw features vs correlated groups."""
    raw = pd.read_csv(RESULTS / "agreement_between.csv")
    grp = pd.read_csv(RESULTS / "agreement_between_grouped.csv")
    panels = [(raw, "telco", "IBM Telco, raw"), (grp, "telco", "IBM Telco, grouped"),
              (raw, "orange", "MLC++, raw"), (grp, "orange", "MLC++, grouped")]
    fig, axes = plt.subplots(2, 2, figsize=(COL_WIDTH, 3.2), layout="constrained")
    for ax, (df, ds, title) in zip(axes.ravel(), panels):
        mat = tau_matrix(df, ds).to_numpy()[1:, :-1]  # rows RF..CB, columns LR..LGB
        shown = np.ma.masked_where(np.triu(np.ones_like(mat, dtype=bool), k=1), mat)
        im = ax.imshow(shown, cmap="Blues", vmin=0, vmax=1)
        for i in range(mat.shape[0]):
            for j in range(i + 1):
                ax.text(j, i, f"{mat[i, j]:.2f}", ha="center", va="center", fontsize=6.5,
                        color="white" if mat[i, j] > 0.6 else INK)
        ax.set_xticks(range(4), SHORT[:-1])
        ax.set_yticks(range(4), SHORT[1:])
        ax.set_title(title)
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.tick_params(length=0)
    fig.colorbar(im, ax=axes, shrink=0.6, label="Kendall tau")
    fig.savefig(FIGURES / "fig2_agreement.png", dpi=300)


if __name__ == "__main__":
    FIGURES.mkdir(exist_ok=True)
    fig_scores()
    fig_agreement()
    print(f"Saved figures to {FIGURES}")
