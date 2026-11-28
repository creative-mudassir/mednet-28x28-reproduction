"""
Generates every figure used in the write-up, at 300 dpi, sized for a 6.5in text column.

Re-runnable: it picks up whichever runs currently exist (the two DermaMNIST
control runs are added to Figures 2-4 automatically once their logs appear).

Palette is the validated categorical set (blue/orange/aqua/violet), which clears
the all-pairs CVD and normal-vision gates on a light surface; the aqua slot sits
below 3:1 contrast, so every figure using it also carries direct value labels or
a companion table in the paper.
"""

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIGDIR = os.path.join(ROOT, "analysis", "figures")
os.makedirs(FIGDIR, exist_ok=True)

S1, S2, S3, S4 = "#2a78d6", "#eb6834", "#1baf7a", "#4a3aa7"
INK, INK2, MUTED = "#0b0b0b", "#52514e", "#898781"
GRID, BASELINE_C, SURFACE = "#e1e0d9", "#c3c2b7", "#fcfcfb"
SEQ = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE,
    "font.family": "sans-serif",
    "font.sans-serif": ["Segoe UI", "DejaVu Sans", "Arial"],
    "font.size": 8,
    "axes.edgecolor": BASELINE_C, "axes.labelcolor": INK2,
    "axes.titlecolor": INK, "axes.titlesize": 9, "axes.titleweight": "bold",
    "xtick.color": MUTED, "ytick.color": MUTED,
    "xtick.labelcolor": INK2, "ytick.labelcolor": INK2,
    "grid.color": GRID, "grid.linewidth": 0.6,
    "legend.frameon": False, "legend.fontsize": 7,
    "axes.spines.top": False, "axes.spines.right": False,
})

SHORT = {
    "actinic_keratoses_and_intraepithelial_carcinoma": "akiec",
    "basal_cell_carcinoma": "bcc",
    "benign_keratosis-like_lesions": "bkl",
    "dermatofibroma": "df",
    "melanocytic_nevi": "nv",
    "melanoma": "mel",
    "vascular_lesions": "vasc",
    "immature_granulocytes(myelocytes,_metamyelocytes_and_promyelocytes)": "ig",
    "choroidal_neovascularization": "CNV",
    "diabetic_macular_edema": "DME",
    "drusen": "DRUSEN",
    "normal": "NORMAL",
}


def short(c):
    return SHORT.get(c, c[:12])


def tidy(ax, ygrid=True):
    ax.set_axisbelow(True)
    if ygrid:
        ax.grid(axis="y", linewidth=0.6)
        ax.grid(axis="x", visible=False)
    ax.tick_params(length=0)


with open(os.path.join(ROOT, "analysis", "per_class_results.json")) as f:
    R = json.load(f)


# ---------------------------------------------------------------- Figure 1
def fig1_class_imbalance():
    sets = [("dermamnist", "DermaMNIST"), ("bloodmnist", "BloodMNIST"), ("octmnist", "OCTMNIST")]
    fig, axes = plt.subplots(1, 3, figsize=(5.2, 2.35))
    for ax, (ds, name) in zip(axes, sets):
        d = os.path.join(ROOT, "data", ds, "train")
        classes = sorted(os.listdir(d))
        counts = [len(os.listdir(os.path.join(d, c))) for c in classes]
        order = np.argsort(counts)
        classes = [short(classes[i]) for i in order]
        counts = [counts[i] for i in order]
        ax.barh(classes, counts, color=S1, height=0.68)
        ratio = max(counts) / min(counts)
        ax.set_title(f"{name}\nimbalance ratio {ratio:.0f}:1", fontsize=9)
        ax.set_xlabel("training images", fontsize=8)
        for y, v in enumerate(counts):
            ax.text(v + max(counts) * 0.02, y, f"{v:,}", va="center", fontsize=7, color=INK2)
        ax.set_xlim(0, max(counts) * 1.28)
        ax.set_axisbelow(True)
        ax.grid(axis="x", linewidth=0.6)
        ax.grid(axis="y", visible=False)
        ax.tick_params(length=0, labelsize=7.5)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGDIR, "fig1_class_imbalance.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------- Figure 2
def fig2_training_and_metrics():
    """Panel (a): validation curves. Panel (b): accuracy vs balanced accuracy."""
    series = [
        ("_archived_aborted_run3/dermamnist_epoch_log_prev.csv", "Baseline", S1),
        ("logs/dermamnist_cbam_uniform_epoch_log.csv", "Uniform 70ep", S4),
        ("logs/dermamnist_cbam_alpha_epoch_log.csv", "$\\alpha$ only", S3),
        ("logs/dermamnist_cbam_epoch_log.csv", "Sampler + $\\alpha$", S2),
    ]
    fig, (axa, axb) = plt.subplots(1, 2, figsize=(5.2, 2.35))

    plotted = 0
    for path, label, color in series:
        full = os.path.join(ROOT, path)
        if not os.path.exists(full):
            continue
        h = pd.read_csv(full)
        axa.plot(h["Epoch"], h["Val_Acc"], color=color, linewidth=1.5,
                 label=label, solid_capstyle="round")
        plotted += 1
    axa.axhline(66.88, color=MUTED, linewidth=0.9, linestyle=(0, (4, 3)))
    axa.text(0.98, 68.4, "majority-class rate", fontsize=6.5, color=MUTED,
             transform=axa.get_yaxis_transform(), ha="right", va="bottom")
    axa.set_xlabel("Epoch", fontsize=8)
    axa.set_ylabel("Validation accuracy (%)", fontsize=8)
    axa.set_title("(a) Training dynamics", fontsize=8.5)
    axa.legend(loc="lower right", fontsize=6.5, ncol=1)
    axa.set_xlim(0, None)
    tidy(axa)

    runs = present_derma()
    acc = [R[k]["accuracy"] for k, _ in runs]
    bal = [R[k]["balanced_accuracy"] for k, _ in runs]
    labels = [lbl.replace("\n", " ").replace(" 70 epochs", "").replace("+ early stop", "+ ES")
              for _, lbl in runs]
    x = np.arange(len(runs))
    w = 0.38
    b1 = axb.bar(x - w / 2, acc, w, label="Overall acc.", color=S1,
                 edgecolor=SURFACE, linewidth=0.8)
    b2 = axb.bar(x + w / 2, bal, w, label="Balanced acc.", color=S2,
                 edgecolor=SURFACE, linewidth=0.8)
    for bars in (b1, b2):
        for b in bars:
            axb.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.2,
                     f"{b.get_height():.0f}", ha="center", fontsize=6.5, color=INK2)
    axb.axhline(66.88, color=MUTED, linewidth=0.9, linestyle=(0, (4, 3)))
    axb.set_xticks(x, labels, fontsize=6.5, rotation=18, ha="right")
    axb.set_ylabel("Accuracy (%)", fontsize=8)
    axb.set_ylim(0, 100)
    axb.set_title("(b) Two metrics, opposite verdicts", fontsize=8.5)
    axb.legend(loc="upper right", fontsize=6.5)
    tidy(axb)

    fig.tight_layout(w_pad=1.4)
    fig.savefig(os.path.join(FIGDIR, "fig2_training_and_metrics.png"), dpi=300,
                bbox_inches="tight")
    plt.close(fig)
    return plotted


# ---------------------------------------------------------------- Figure 3
DERMA_ORDER = [
    ("dermamnist_baseline", "Uniform\n+ early stop"),
    ("dermamnist_cbam_uniform", "Uniform\n70 epochs"),
    ("dermamnist_cbam_alpha", "Inverse-freq $\\alpha$\n70 epochs"),
    ("dermamnist_cbam_combined", "Sampler + $\\alpha$\n70 epochs"),
]


def present_derma():
    return [(k, lbl) for k, lbl in DERMA_ORDER if k in R]


def fig3_acc_vs_balanced():
    runs = present_derma()
    labels = [lbl for _, lbl in runs]
    acc = [R[k]["accuracy"] for k, _ in runs]
    bal = [R[k]["balanced_accuracy"] for k, _ in runs]

    x = np.arange(len(runs))
    w = 0.36
    fig, ax = plt.subplots(figsize=(5.2, 2.5))
    b1 = ax.bar(x - w / 2, acc, w, label="Overall accuracy", color=S1,
                edgecolor=SURFACE, linewidth=1.0)
    b2 = ax.bar(x + w / 2, bal, w, label="Balanced accuracy (macro recall)", color=S2,
                edgecolor=SURFACE, linewidth=1.0)
    for bars in (b1, b2):
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.0,
                    f"{b.get_height():.1f}", ha="center", fontsize=7.5, color=INK2)
    ax.axhline(66.88, color=MUTED, linewidth=1.0, linestyle=(0, (4, 3)))
    ax.text(len(runs) - 0.45, 68.0, "majority-class rate", fontsize=7.5,
            color=MUTED, ha="right")
    ax.set_xticks(x, labels, fontsize=8)
    ax.set_ylabel("Accuracy (%)")
    ax.set_ylim(0, 100)
    ax.set_title("DermaMNIST: overall accuracy hides what balanced accuracy shows")
    ax.legend(loc="upper right")
    tidy(ax)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGDIR, "fig3_acc_vs_balanced.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------- Figure 4
def fig4_perclass_f1():
    runs = present_derma()
    ref = R[runs[0][0]]
    classes = ref["classes"]
    sup = {c: ref["per_class"][c]["support"] for c in classes}
    classes = sorted(classes, key=lambda c: sup[c])
    xt = [f"{short(c)}\nn={sup[c]}" for c in classes]

    colors = [S1, S4, S3, S2]
    x = np.arange(len(classes))
    n = len(runs)
    w = 0.8 / n
    fig, ax = plt.subplots(figsize=(5.2, 2.5))
    for i, ((k, lbl), col) in enumerate(zip(runs, colors)):
        vals = [R[k]["per_class"][c]["f1"] for c in classes]
        off = (i - (n - 1) / 2) * w
        ax.bar(x + off, vals, w, label=lbl.replace("\n", " "), color=col,
               edgecolor=SURFACE, linewidth=0.8)
    ax.set_xticks(x, xt, fontsize=7.5)
    ax.set_ylabel("Per-class F1")
    ax.set_ylim(0, 1.0)
    ax.set_title("DermaMNIST per-class F1, classes ordered by test support")
    ax.legend(loc="upper left", ncol=2)
    tidy(ax)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGDIR, "fig4_perclass_f1.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------- Figure 5
def fig5_confusion():
    pair = [("dermamnist_baseline", "Uniform + early stopping"),
            ("dermamnist_cbam_alpha", "Inverse-frequency $\\alpha$")]
    pair = [(k, t) for k, t in pair if k in R]
    if len(pair) < 2:
        pair = [("dermamnist_baseline", "Uniform + early stopping"),
                ("dermamnist_nocbam_alpha", "Inverse-frequency $\\alpha$ (no CBAM)")]
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("seqblue", SEQ)

    fig, axes = plt.subplots(1, 2, figsize=(5.2, 2.7))
    for ax, (k, title) in zip(axes, pair):
        cm = np.array(R[k]["confusion_matrix"], dtype=float)
        cmn = cm / cm.sum(axis=1, keepdims=True)
        labels = [short(c) for c in R[k]["classes"]]
        im = ax.imshow(cmn, cmap=cmap, vmin=0, vmax=1)
        ax.set_xticks(range(len(labels)), labels, rotation=90, fontsize=7)
        ax.set_yticks(range(len(labels)), labels, fontsize=7)
        ax.set_title(title, fontsize=9)
        ax.set_xlabel("Predicted", fontsize=8)
        if ax is axes[0]:
            ax.set_ylabel("True", fontsize=8)
        for i in range(len(labels)):
            for j in range(len(labels)):
                v = cmn[i, j]
                if v >= 0.005:
                    ax.text(j, i, f"{v:.2f}".lstrip("0"), ha="center", va="center",
                            fontsize=6, color="white" if v > 0.5 else INK2)
        ax.grid(False)
        ax.tick_params(length=0)
    fig.colorbar(im, ax=axes, fraction=0.025, pad=0.02,
                 label="row-normalised rate")
    fig.savefig(os.path.join(FIGDIR, "fig5_confusion.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------- Figure 6
def fig6_cbam():
    data = [("DermaMNIST", "dermamnist_cbam_alpha", "dermamnist_nocbam_alpha"),
            ("BloodMNIST", "bloodmnist_cbam_alpha", "bloodmnist_nocbam_alpha"),
            ("OCTMNIST", "octmnist_cbam_alpha", "octmnist_nocbam_alpha")]
    data = [(n, a, b) for n, a, b in data if a in R and b in R]
    names = [n for n, _, _ in data]
    x = np.arange(len(names))
    w = 0.36

    fig, axes = plt.subplots(1, 2, figsize=(5.2, 2.3))
    for ax, metric, title, lo in [
        (axes[0], "accuracy", "Test accuracy (%)", 0),
        (axes[1], "auc", "Test AUC (macro, OvR)", 0.80),
    ]:
        cb = [R[a][metric] for _, a, _ in data]
        nb = [R[b][metric] for _, _, b in data]
        b1 = ax.bar(x - w / 2, cb, w, label="With CBAM", color=S1,
                    edgecolor=SURFACE, linewidth=1.0)
        b2 = ax.bar(x + w / 2, nb, w, label="Without CBAM", color=S2,
                    edgecolor=SURFACE, linewidth=1.0)
        span = (max(cb + nb) - lo) if metric == "auc" else 100
        for bars in (b1, b2):
            for b in bars:
                fmt = f"{b.get_height():.3f}" if metric == "auc" else f"{b.get_height():.1f}"
                ax.text(b.get_x() + b.get_width() / 2, b.get_height() + span * 0.02,
                        fmt, ha="center", fontsize=7, color=INK2)
        ax.set_xticks(x, names, fontsize=8)
        ax.set_title(title, fontsize=9)
        ax.set_ylim(lo, 1.03 if metric == "auc" else 108)
        tidy(ax)
    axes[0].legend(loc="lower left")
    fig.suptitle("Effect of the CBAM attention module at 28$\\times$28",
                 fontsize=10, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGDIR, "fig6_cbam.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    fig1_class_imbalance()
    n = fig2_training_and_metrics()
    fig4_perclass_f1()
    fig5_confusion()
    fig6_cbam()
    print(f"Figures written to {FIGDIR} (Fig 2 has {n} series)")
    for f in sorted(os.listdir(FIGDIR)):
        print("  ", f)
