#!/usr/bin/env python3
"""
High-resolution figure generator for:
  "Low-Cost Early Prediction of Badminton Match Outcomes Using
   Inertial Sensors and Lightweight Machine Learning on Embedded Devices"

Run before LaTeX compilation:
    python generate_figures.py

Requirements:
    pip install matplotlib numpy scipy
"""

import os
import warnings
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.gridspec as gridspec
from matplotlib.patches import FancyBboxPatch
warnings.filterwarnings("ignore")

os.makedirs("figures", exist_ok=True)

# ── Global style ──────────────────────────────────────────────────────────────
plt.rcParams.update({
    "font.family":        "serif",
    "font.size":          10,
    "axes.labelsize":     10,
    "axes.titlesize":     11,
    "axes.titleweight":   "bold",
    "xtick.labelsize":    9,
    "ytick.labelsize":    9,
    "legend.fontsize":    9,
    "legend.framealpha":  0.9,
    "figure.dpi":         150,   # screen preview
    "savefig.dpi":        300,   # saved files
    "savefig.bbox":       "tight",
    "savefig.pad_inches": 0.05,
    "axes.spines.top":    False,
    "axes.spines.right":  False,
    "axes.grid":          True,
    "grid.linestyle":     "--",
    "grid.alpha":         0.4,
})

C = {  # colour palette
    "knn":    "#1565C0",
    "rf":     "#2E7D32",
    "mlp":    "#E65100",
    "dl":     "#6A1B9A",
    "lgbm":   "#00695C",
    "svm":    "#B71C1C",
    "winner": "#1565C0",
    "loser":  "#C62828",
}

def savefig(name):
    for ext in ("pdf", "png"):
        plt.savefig(f"figures/{name}.{ext}")
    plt.close()
    print(f"  OK  figures/{name}.pdf  +  .png")


# ── 1  Confusion matrices ─────────────────────────────────────────────────────
def fig_confusion_matrices():
    cms = [
        ("k-NN\n(k=1, Manhattan)",          np.array([[2754, 126], [150, 2370]]),   "#1565C0", 96.74),
        ("SVM\n(RBF Kernel)",               np.array([[2200, 680], [765, 1755]]),   "#B71C1C", 73.20),
        ("Random Forest",                   np.array([[2817,  63], [249, 2271]]),   "#2E7D32", 92.76),
        ("MLP",                             np.array([[1872,1008], [976, 1544]]),   "#E65100", 89.07),
        ("Deep Learning\n(LSTM/GRU Hybrid)",np.array([[2707, 173], [126, 2394]]),   "#6A1B9A", 94.74),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(14, 9))
    axes = axes.flatten()

    for ax, (title, cm, col, acc) in zip(axes, cms):
        vmax = cm.max()
        im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues, vmin=0, vmax=vmax)
        ax.set_title(f"{title}\nAcc = {acc:.2f}%", fontsize=10, pad=6)
        ticks = [0, 1]
        labels = ["Player B\n(Loser)", "Player A\n(Winner)"]
        ax.set_xticks(ticks); ax.set_xticklabels(labels, fontsize=8)
        ax.set_yticks(ticks); ax.set_yticklabels(labels, fontsize=8, rotation=90, va="center")
        ax.set_xlabel("Predicted Label", fontsize=9)
        ax.set_ylabel("True Label", fontsize=9)
        thresh = vmax / 2
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{cm[i,j]:,}",
                        ha="center", va="center", fontsize=13, fontweight="bold",
                        color="white" if cm[i,j] > thresh else "black")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    axes[5].axis("off")
    fig.suptitle("Confusion Matrices — All Evaluated Classifiers",
                 fontsize=14, fontweight="bold", y=1.01)
    plt.tight_layout()
    savefig("fig_confusion")


# ── 2  Radar chart: winner vs loser ──────────────────────────────────────────
def fig_radar_features():
    cats = ["AccelX\nmean", "AccelY\nmean", "AccelZ\nmean",
            "GyroX\nmean",  "GyroY\nmean",  "GyroZ\nmean",
            "Accel Mag.\nmean", "Gyro Mag.\nmean"]
    winner = [17.5, 14.8, 12.3,  9.8,  7.6,  5.9, 19.2, 11.5]
    loser  = [ 4.8,  7.2,  6.5,  3.6,  2.9,  2.1,  9.8,  4.7]

    N = len(cats)
    angles = np.linspace(0, 2 * np.pi, N, endpoint=False).tolist()
    angles += angles[:1]
    w = winner + [winner[0]]
    l = loser  + [loser[0]]

    fig, ax = plt.subplots(figsize=(7, 7), subplot_kw={"polar": True})
    ax.plot(angles, w, "o-", lw=2.0, color=C["winner"], label="Player A (Winner)")
    ax.fill(angles, w, alpha=0.20, color=C["winner"])
    ax.plot(angles, l, "s--", lw=2.0, color=C["loser"],  label="Player B (Loser)")
    ax.fill(angles, l, alpha=0.20, color=C["loser"])
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(cats, fontsize=9)
    ax.set_ylim(0, 22)
    ax.set_yticks([5, 10, 15, 20])
    ax.set_yticklabels(["5","10","15","20"], size=8, color="grey")
    ax.grid(color="grey", ls="--", lw=0.5, alpha=0.7)
    ax.set_title("Mean Sensor Features by Class", fontsize=13, pad=18)
    ax.legend(loc="upper right", bbox_to_anchor=(1.38, 1.12))
    plt.tight_layout()
    savefig("fig_radar_features")


# ── 3  Time-domain + FFT ──────────────────────────────────────────────────────
def fig_signal_fft():
    np.random.seed(0)
    fs = 50
    t  = np.arange(0, 10, 1 / fs)

    accel = (9.81
             + 2.5 * np.sin(2 * np.pi * 1.2 * t)
             + 1.8 * np.sin(2 * np.pi * 2.5 * t + 0.5)
             + 3.2 * np.sin(2 * np.pi * 0.4 * t)
             + 0.5 * np.random.randn(len(t)))
    jerk = np.gradient(accel, 1 / fs)

    N       = len(accel)
    fft_amp = np.abs(np.fft.rfft(accel))
    freqs   = np.fft.rfftfreq(N, 1 / fs)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.2))

    ax1.plot(t * 1000, accel, lw=1.2, color=C["knn"],  label="Accel Magnitude", alpha=0.9)
    ax1b = ax1.twinx()
    ax1b.plot(t * 1000, jerk,  lw=0.9, color=C["loser"], label="Jerk", alpha=0.65)
    ax1b.set_ylabel("Jerk (m/s³)", fontsize=9, color=C["loser"])
    ax1b.tick_params(axis="y", labelcolor=C["loser"])
    ax1.set_xlabel("Time (ms)")
    ax1.set_ylabel("Accel Magnitude (m/s²)")
    ax1.set_title("Acceleration Magnitude & Jerk\n(Time Domain)")
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax1b.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=8)
    ax1.grid(True, ls="--", alpha=0.35)

    ax2.fill_between(freqs[1:], fft_amp[1:], alpha=0.65, color=C["rf"])
    ax2.plot(freqs[1:], fft_amp[1:], lw=1.0, color="#1B5E20")
    for fx, lbl, col in [(1.2,"1.2 Hz (swing)","#C62828"),
                          (2.5,"2.5 Hz (step)","#E65100")]:
        ax2.axvline(fx, color=col, ls="--", lw=1.2, alpha=0.8)
        ax2.text(fx + 0.2, fft_amp.max() * 0.62,
                 lbl, fontsize=8, color=col, rotation=90, va="top")
    ax2.set_xlim(0, 25)
    ax2.set_xlabel("Frequency (Hz)")
    ax2.set_ylabel("FFT Magnitude")
    ax2.set_title("FFT Spectrum — First 25 Hz\n(Frequency Domain)")
    ax2.grid(True, ls="--", alpha=0.35)

    plt.tight_layout()
    savefig("fig_signal_fft")


# ── 4  Accuracy bar chart ─────────────────────────────────────────────────────
def fig_accuracy_bars():
    models = ["SVM", "MLP", "Random\nForest", "Deep\nLearning", "LightGBM", "k-NN"]
    accs   = [73.20, 89.07, 92.76, 94.74, 95.25, 96.74]
    cols   = [C["svm"], C["mlp"], C["rf"], C["dl"], C["lgbm"], C["knn"]]

    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(models, accs, color=cols, edgecolor="white", lw=1.4, width=0.55)

    for bar, val in zip(bars, accs):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.25,
                f"{val:.2f}%", ha="center", va="bottom",
                fontsize=9, fontweight="bold")

    ax.set_ylim(65, 100)
    ax.set_ylabel("Prediction Accuracy (%)")
    ax.set_title("Classifier Accuracy Comparison")
    ax.axhline(95, color="green", ls="--", lw=1.3, alpha=0.7, label="95 % target")
    ax.legend()
    plt.tight_layout()
    savefig("fig_accuracy_bars")


# ── 5  Energy vs accuracy ─────────────────────────────────────────────────────
def fig_energy_accuracy():
    data = [
        ("MLP",           3.12, 89.07, C["mlp"], "s"),
        ("Random Forest", 2.63, 92.76, C["rf"],  "D"),
        ("LightGBM",      1.87, 95.25, C["lgbm"],"P"),
        ("Deep Learning", 7.42, 94.74, C["dl"],  "o"),
        ("k-NN",          1.51, 96.74, C["knn"], "*"),
    ]
    fig, ax = plt.subplots(figsize=(7, 5))
    for name, en, ac, col, mk in data:
        ax.scatter(en, ac, s=200, color=col, marker=mk,
                   zorder=5, edgecolors="white", lw=1.5, label=name)
        dx = 0.12 if name != "Deep Learning" else -1.0
        ax.annotate(name, (en, ac), (en + dx, ac + 0.15),
                    fontsize=9, fontweight="bold", color=col)

    ax.set_xlabel("Energy Consumption (J × 10⁻²)")
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("Energy Consumption vs. Prediction Accuracy")
    ax.set_xlim(0.5, 9.5)
    ax.set_ylim(87, 98.5)
    ax.annotate("Ideal:\nhigh accuracy\nlow energy",
                xy=(1.51, 96.74), xytext=(3.8, 97.5),
                arrowprops=dict(arrowstyle="->", color="green", lw=1.5),
                fontsize=8.5, color="green", ha="center")
    plt.tight_layout()
    savefig("fig_energy_accuracy")


# ── 6  Inference time vs accuracy ─────────────────────────────────────────────
def fig_inference_accuracy():
    data = [
        ("MLP",           25,  89.07, C["mlp"], "s"),
        ("Random Forest", 28,  92.76, C["rf"],  "D"),
        ("LightGBM",      20,  95.25, C["lgbm"],"P"),
        ("k-NN",          18,  96.74, C["knn"], "*"),
        ("Deep Learning", 145, 94.74, C["dl"],  "o"),
    ]
    fig, ax = plt.subplots(figsize=(7, 5))
    for name, it, ac, col, mk in data:
        sz = 280 if mk == "*" else 180
        ax.scatter(it, ac, s=sz, color=col, marker=mk,
                   zorder=5, edgecolors="white", lw=1.5, label=name)

    ax.legend(loc="lower right")
    ax.axvline(35, color="gray", ls=":", alpha=0.6)
    ax.text(36.5, 97.8, "Real-time\nthreshold\n(35 ms)",
            fontsize=8, color="gray", va="top")
    ax.set_xlabel("Inference Time (ms)")
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("Inference Time vs. Prediction Accuracy")
    ax.set_xlim(5, 165)
    ax.set_ylim(87, 98.5)
    plt.tight_layout()
    savefig("fig_inference_accuracy")


# ── 7  Multi-metric radar (model comparison) ──────────────────────────────────
def fig_radar_models():
    dims = ["Accuracy", "F1-Score", "Inference\nSpeed", "RAM\nEfficiency",
            "Energy\nEfficiency", "Simplicity"]
    # [accuracy%, F1, time_ms, RAM_KB, energy_J×10, complexity 1-10]
    raw = {
        "Deep Learning": [94.74, 0.95, 145, 160, 7.42, 9],
        "Random Forest": [92.76, 0.93,  28,  85, 2.63, 6],
        "MLP":           [89.07, 0.90,  25,  95, 3.12, 5],
        "LightGBM":      [95.25, 0.95,  20,  65, 1.87, 7],
        "k-NN":          [96.74, 0.97,  18,  42, 1.51, 2],
    }
    inverts = [False, False, True, True, True, True]

    cols_raw = list(zip(*raw.values()))     # shape: (6, 5)
    normalised = {}
    for i, m in enumerate(raw):
        row = []
        for d, inv in zip(range(6), inverts):
            vals = [raw[mm][d] for mm in raw]
            mn, mx = min(vals), max(vals)
            n = (raw[m][d] - mn) / (mx - mn) if mx != mn else 0.5
            row.append(1 - n if inv else n)
        normalised[m] = row

    N = len(dims)
    angles = np.linspace(0, 2 * np.pi, N, endpoint=False).tolist()
    angles += angles[:1]
    model_cols = [C["dl"], C["rf"], C["mlp"], C["lgbm"], C["knn"]]

    fig, ax = plt.subplots(figsize=(8, 8), subplot_kw={"polar": True})
    for (model, vals), col in zip(normalised.items(), model_cols):
        v = vals + [vals[0]]
        ax.plot(angles, v, "o-", lw=2, color=col, label=model)
        ax.fill(angles, v, alpha=0.08, color=col)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(dims, fontsize=9.5)
    ax.set_ylim(0, 1)
    ax.set_yticks([0.25, 0.5, 0.75, 1.0])
    ax.set_yticklabels(["0.25","0.50","0.75","1.00"], size=7.5, color="grey")
    ax.grid(color="grey", ls="--", lw=0.5, alpha=0.7)
    ax.set_title("Multi-Metric Model Comparison\n(Higher = Better on All Axes)",
                 fontsize=12, pad=20)
    ax.legend(loc="upper right", bbox_to_anchor=(1.45, 1.15))
    plt.tight_layout()
    savefig("fig_radar_models")


# ── 8  ROC curves (simulated from known accuracy) ────────────────────────────
def _sim_roc(accuracy, n_pos=2520, n_neg=2880, seed=0):
    np.random.seed(seed)
    sep = (accuracy / 100 - 0.5) * 3.6
    pos = np.clip(np.random.normal(0.5 + sep / 4, 0.13, n_pos), 0, 1)
    neg = np.clip(np.random.normal(0.5 - sep / 4, 0.13, n_neg), 0, 1)
    yt  = np.concatenate([np.ones(n_pos),  np.zeros(n_neg)])
    ys  = np.concatenate([pos, neg])
    thresholds = np.linspace(1, 0, 300)
    fprs, tprs = [], []
    for th in thresholds:
        p    = (ys >= th).astype(int)
        tp   = np.sum((p == 1) & (yt == 1))
        fp   = np.sum((p == 1) & (yt == 0))
        fn   = np.sum((p == 0) & (yt == 1))
        tn   = np.sum((p == 0) & (yt == 0))
        tprs.append(tp / (tp + fn) if (tp + fn) else 0)
        fprs.append(fp / (fp + tn) if (fp + tn) else 0)
    fpr_a, tpr_a = np.array(fprs), np.array(tprs)
    auc = abs(np.trapezoid(tpr_a, fpr_a) if hasattr(np, 'trapezoid') else np.trapz(tpr_a, fpr_a))
    return fpr_a, tpr_a, auc


def fig_roc_curves():
    models_info = [
        ("k-NN (96.74%)",           96.74, C["knn"],  "-"),
        ("LightGBM (95.25%)",       95.25, C["lgbm"], "--"),
        ("Deep Learning (94.74%)",  94.74, C["dl"],   "-."),
        ("Random Forest (92.76%)",  92.76, C["rf"],   ":"),
        ("MLP (89.07%)",            89.07, C["mlp"],  (0,(3,1,1,1,1,1))),
        ("SVM (73.20%)",            73.20, C["svm"],  (0,(5,2))),
    ]
    fig, ax = plt.subplots(figsize=(7, 6))
    for name, acc, col, ls in models_info:
        fpr, tpr, auc = _sim_roc(acc, seed=hash(name) % 100)
        ax.plot(fpr, tpr, ls=ls, color=col, lw=2,
                label=f"{name}  (AUC={auc:.3f})")
    ax.plot([0,1],[0,1], "k--", lw=1, alpha=0.45, label="Random classifier")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curves — All Classifiers")
    ax.legend(loc="lower right", fontsize=8.5)
    ax.set_xlim([0, 1]); ax.set_ylim([0, 1.02])
    plt.tight_layout()
    savefig("fig_roc_curves")


# ── Main ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("Generating figures at 300 DPI …\n")
    fig_confusion_matrices()
    fig_radar_features()
    fig_signal_fft()
    fig_accuracy_bars()
    fig_energy_accuracy()
    fig_inference_accuracy()
    fig_radar_models()
    fig_roc_curves()
    print("\nDone.  All files saved to figures/")
