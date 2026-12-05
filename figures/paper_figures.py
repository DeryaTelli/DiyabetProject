"""Figures 2 and 3 of the paper, in English and Turkish.

Usage (from the repository root):
    python figures/paper_figures.py [output folder]

Inputs:
    results/all_subgroup_scenario_comparison.csv  (income_scenario_comparison.py)
    data/diabetes.csv                              (main.py)
    models/logistic_smote.joblib, models/random_forest.joblib  (final_evaluation.py)

Outputs (default folder: figures/output):
    fig2_subgroups_en.png, fig2_subgroups_tr.png
    fig3_roc_en.png, fig3_roc_tr.png

Series are told apart by hatch pattern and line style as well as color,
so the figures stay readable when printed in grayscale.
"""
import os
import sys

import joblib
import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import train_test_split

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "figures", "output")
os.makedirs(OUT, exist_ok=True)

C = ["#2a78d6", "#eb6834", "#1baf7a"]
HATCH = ["", "////", "...."]
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9,
                     "axes.edgecolor": GRID, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "hatch.linewidth": 0.6})

TEXT = {
    "en": dict(dec=".", baseline="Baseline", titles={"Age": "Age group", "Income": "Income group"},
               fnr="False negative rate (FNR)", fpr="False positive rate (FPR)",
               rf="RF (class-weighted)", random="Random classifier",
               xroc="False positive rate", yroc="True positive rate"),
    "tr": dict(dec=",", baseline="Temel", titles={"Age": "Yaş grubu", "Income": "Gelir grubu"},
               fnr="Yanlış negatif oranı (FNR)", fpr="Yanlış pozitif oranı (FPR)",
               rf="RF (sınıf ağırlıklı)", random="Rastgele sınıflandırıcı",
               xroc="Yanlış pozitif oranı", yroc="Gerçek pozitif oranı"),
}
ORDER = {"Age": ["18-34", "35-54", "55+"], "Income": ["Dusuk", "Orta", "Yuksek"]}
INCOME_LABEL = {"Dusuk": "<$20k", "Orta": "$20k-50k", "Yuksek": ">=$50k"}


def style(ax, fmt):
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.yaxis.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    ax.yaxis.set_major_formatter(fmt)


def bars(ax, cats, series, names, dec, fmt, ylabel=None):
    n = len(series)
    w = 0.8 / n
    for i, (vals, name) in enumerate(zip(series, names)):
        xs = [j + (i - (n - 1) / 2) * w for j in range(len(cats))]
        ax.bar(xs, vals, w * 0.92, color=C[i], label=name, edgecolor=INK, lw=0.6, hatch=HATCH[i])
        for x, v in zip(xs, vals):
            ax.text(x, v + 0.012, f"{v:.2f}".replace(".", dec), ha="center", va="bottom",
                    fontsize=7, color=INK2)
    ax.set_xticks(range(len(cats)))
    ax.set_xticklabels(cats)
    if ylabel:
        ax.set_ylabel(ylabel)
    style(ax, fmt)


g = pd.read_csv(os.path.join(ROOT, "results", "all_subgroup_scenario_comparison.csv"))
g = g[(g.Model == "Logistic Regression") & g.Scenario.isin(["Baseline", "SMOTE"])]

df = pd.read_csv(os.path.join(ROOT, "data", "diabetes.csv"))
X = df.drop(columns=["Diabetes_binary"])
y = df["Diabetes_binary"]
_, Xte, _, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
scores = {f: joblib.load(os.path.join(ROOT, "models", f"{f}.joblib")).predict_proba(Xte)[:, 1]
          for f in ["logistic_smote", "random_forest"]}

for lang, t in TEXT.items():
    dec = t["dec"]
    fmt = FuncFormatter(lambda v, _, d=dec: f"{v:.1f}".replace(".", d))

    # Figure 2: FNR and FPR by age and income group, LR baseline vs. SMOTE
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.2), sharey="row")
    for c, att in enumerate(["Age", "Income"]):
        for r, met in enumerate(["FNR", "FPR"]):
            ax = axes[r, c]
            sub = g[g.Group_Type == att]
            series = [[sub[(sub.Scenario == s) & (sub.Group == k)][met].item() for s in ["Baseline", "SMOTE"]]
                      for k in ORDER[att]]
            bars(ax, [t["baseline"], "SMOTE"], series, [INCOME_LABEL.get(k, k) for k in ORDER[att]],
                 dec, fmt, ylabel=(t["fnr"] if met == "FNR" else t["fpr"]) if c == 0 else None)
            ax.set_ylim(0, 1.08)
            ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
            if r == 0:
                ax.set_title(t["titles"][att], color=INK, fontsize=10, loc="left", pad=22)
                ax.legend(frameon=False, fontsize=8, loc="lower left", ncol=3,
                          bbox_to_anchor=(0, 1.0), borderaxespad=0.2)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, f"fig2_subgroups_{lang}.png"), dpi=300, facecolor="white")
    plt.close(fig)

    # Figure 3: ROC curves of the optimized final models on the test set
    fig, ax = plt.subplots(figsize=(4.6, 4.0))
    for (name, f), col, ls in zip([("LR + SMOTE", "logistic_smote"), (t["rf"], "random_forest")],
                                  C, ["-", (0, (6, 2))]):
        fpr, tpr, _ = roc_curve(yte, scores[f])
        auc = f"{roc_auc_score(yte, scores[f]):.3f}".replace(".", dec)
        ax.plot(fpr, tpr, color=col, lw=2, ls=ls, label=f"{name}  (AUC = {auc})")
    ax.plot([0, 1], [0, 1], color=INK2, lw=1, ls=":", label=t["random"])
    ax.set_xlabel(t["xroc"])
    ax.set_ylabel(t["yroc"])
    ax.spines[["top", "right"]].set_visible(False)
    for sp in ["left", "bottom"]:
        ax.spines[sp].set_color(GRID)
    ax.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    ax.xaxis.set_major_formatter(fmt)
    ax.yaxis.set_major_formatter(fmt)
    ax.legend(frameon=False, fontsize=7.5, loc="lower right", handlelength=3)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, f"fig3_roc_{lang}.png"), dpi=300, facecolor="white")
    plt.close(fig)

print("Figures saved to", OUT)
