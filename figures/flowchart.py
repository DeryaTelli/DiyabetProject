"""Figure 1 of the paper: the correct pipeline and the leaky preprocessing workflow.

Usage (from the repository root):
    python figures/flowchart.py [output folder]

Needs no data. Writes fig1_flowchart_en.png and fig1_flowchart_tr.png
(default folder: figures/output). The two workflows are told apart by line
style and hatching rather than color, so the figure stays readable in grayscale.
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "figures", "output")
os.makedirs(out, exist_ok=True)
INK, INK2 = "#0b0b0b", "#52514e"

TEXT = {
    "tr": dict(
        correct="Doğru akış (pipeline)", leaky="Sızıntılı akış",
        c=["Veri seti\n253.680 kayıt", "Tabakalı bölme\n%80 eğitim / %20 test",
           "Yalnızca eğitim\nverisinde: ölçekleme\n→ ÖS → SMOTE → model",
           "Test kümesi: gerçek\ndağılım (%13,9 pozitif)\n+ alt grup hata oranları"],
        l=["Veri seti\n253.680 kayıt", "Tüm veride:\nölçekleme + SMOTE",
           "Bölme\n%80 / %20", "Test kümesi:\nsentetik örnek içerir\n(%50 pozitif)"],
        note="ÖS: özellik seçimi (ANOVA F, k = 10); SMOTE: k = 5", out="fig1_flowchart_tr.png"),
    "en": dict(
        correct="Correct workflow (pipeline)", leaky="Leaky workflow",
        c=["Dataset\n253,680 records", "Stratified split\n80% train / 20% test",
           "On training data only:\nscaling → FS\n→ SMOTE → model",
           "Test set: real\ndistribution (13.9% pos.)\n+ subgroup error rates"],
        l=["Dataset\n253,680 records", "On all data:\nscaling + SMOTE",
           "Split\n80% / 20%", "Test set: contains\nsynthetic samples\n(50% positive)"],
        note="FS: feature selection (ANOVA F, k = 10); SMOTE: k = 5", out="fig1_flowchart_en.png"),
}

W, H, GAP = 2.05, 0.95, 0.42
XS = [i * (W + GAP) for i in range(4)]


def row(ax, y, labels, dashed, hatch):
    for i, (x, lab) in enumerate(zip(XS, labels)):
        box = FancyBboxPatch((x, y), W, H, boxstyle="round,pad=0.02,rounding_size=0.08",
                             fc="white", ec=INK, lw=1.2, ls="--" if dashed else "-",
                             hatch=hatch if i in (1, 3) else None)
        ax.add_patch(box)
        # white label background so hatching never covers text
        ax.add_patch(Rectangle((x + 0.12, y + 0.14), W - 0.24, H - 0.28, fc="white", ec="none"))
        ax.text(x + W / 2, y + H / 2, lab, ha="center", va="center", fontsize=7.0, color=INK, linespacing=1.25)
        if i < 3:
            ax.add_patch(FancyArrowPatch((x + W + 0.03, y + H / 2), (x + W + GAP - 0.03, y + H / 2),
                                         arrowstyle="-|>", mutation_scale=10, lw=1.2, color=INK,
                                         ls="--" if dashed else "-"))


for lang, t in TEXT.items():
    fig, ax = plt.subplots(figsize=(7.2, 3.0))
    ax.set_xlim(-0.1, XS[-1] + W + 0.1); ax.set_ylim(-0.25, 2.85); ax.axis("off")
    ax.text(0, 2.62, t["correct"], fontsize=9, fontweight="bold", color=INK, va="center")
    row(ax, 1.55, t["c"], dashed=False, hatch=None)
    ax.text(0, 1.2, t["leaky"], fontsize=9, fontweight="bold", color=INK, va="center")
    row(ax, 0.13, t["l"], dashed=True, hatch="////")
    ax.text(XS[-1] + W, -0.18, t["note"], ha="right", fontsize=6.8, color=INK2)
    fig.tight_layout()
    fig.savefig(f"{out}/{t['out']}", dpi=300, facecolor="white")
    plt.close(fig)
print("Figure saved to", out)
