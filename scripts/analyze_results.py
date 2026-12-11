"""Generate all 8 publication-grade figures and analysis_numbers.json for the Final Technical Report.

    python scripts/analyze_results.py

Reads:
  - data/manifests/video_manifest.csv, data/manifests/test_manifest.csv
  - results/exp0..exp7/ (metrics.json, curves.json, predictions_clip.csv, predictions_window.csv)
  - results/test_eval/ (test_metrics.json, test_predictions_clip.csv, test_predictions_window.csv)
  - data/raw_keypoints/, data/test_keypoints/

Writes:
  - results/figures/fig1_dataset.png .. fig8_handedness_return_stroke.png
  - results/figures/analysis_numbers.json
  - results/experiments.md (4-element causal table: Diagnosis -> Change -> Result -> Interpretation)
"""
import csv
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from utils.pose_data import _canonicalize_upper, load_keypoints, resample_uniform, window_starts

RES = ROOT / "results"
FIG = RES / "figures"
FIG.mkdir(parents=True, exist_ok=True)

EXPS = ["exp0", "exp1", "exp2", "exp3", "exp4", "exp5", "exp6", "exp7"]
EXP_SHORT = {
    "exp0": "Exp 0\nBaseline",
    "exp1": "Exp 1\n30 Hz",
    "exp2": "Exp 2\nUpper-Norm",
    "exp3": "Exp 3\nCNN-GAP",
    "exp4": "Exp 4\nCNN-TPP",
    "exp5": "Exp 5\n+Velocity",
    "exp6": "Exp 6\nMirrorSwap",
    "exp7": "Exp 7\nCosineLR",
}
CLASSES = ["Clap", "Swipe-Left", "Swipe-Right"]
C1, C2, C3, RED = "#257de0", "#f47230", "#00b894", "#d63031"
CLASS_COLOR = {"Clap": C1, "Swipe-Left": C2, "Swipe-Right": C3}
INK, INK2, GRID = "#191919", "#555555", "#e6e6e6"
BLUES = matplotlib.colors.LinearSegmentedColormap.from_list(
    "seq", ["#f4f8fd", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]
)

plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": "#bdbdbd", "axes.labelcolor": INK2, "xtick.color": INK2,
    "ytick.color": INK2, "text.color": INK, "axes.titlecolor": INK, "axes.titlesize": 10,
    "axes.titleweight": "bold", "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "legend.frameon": False, "figure.dpi": 150, "savefig.dpi": 200, "savefig.bbox": "tight",
})

NUM = {}


def rcsv(p):
    with open(p, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def metrics(e):
    return json.load(open(RES / e / "metrics.json", encoding="utf-8"))


def save(fig, name):
    fig.savefig(FIG / name)
    plt.close(fig)
    print("  wrote", name)


def annotate_cm(ax, cm, classes, title, show_ylabel=True):
    pct = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    ax.imshow(pct, cmap=BLUES, vmin=0, vmax=1)
    for i in range(len(classes)):
        for j in range(len(classes)):
            col = "white" if pct[i, j] > 0.55 else (RED if (i != j and cm[i, j] > 0) else INK)
            wt = "bold" if (i == j or cm[i, j] > 0) else "normal"
            ax.text(j, i, f"{pct[i, j]:.0%}\n({cm[i, j]})", ha="center", va="center",
                    fontsize=8.5, color=col, fontweight=wt)
    ax.set_xticks(range(len(classes)), classes)
    if show_ylabel:
        ax.set_yticks(range(len(classes)), classes)
        ax.set_ylabel("True")
    else:
        ax.set_yticks([])
    ax.set_xlabel("Predicted")
    ax.grid(False)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title(title, loc="left", fontsize=9.5)


# ------------------------------------------------------------------ Fig 1: Dataset & Framing Structure
def fig1_dataset():
    tr = rcsv(ROOT / "data/manifests/video_manifest.csv")
    te = rcsv(ROOT / "data/manifests/test_manifest.csv")
    sources = ["UTD-MHAD\n(Full 15fps)", "KTH Action\n(Full 25fps)", "Smart-TV\n(Upper 15fps)"]
    src_keys = ["UTD-MHAD", "KTH Action DB", "Smart-TV Gesture (imsparsh)"]
    views = ["front_0", "oblique_35", "oblique_55"]
    view_lbls = ["Front 0°", "Oblique 35°", "Hard 55°"]

    A = np.array([[sum(1 for r in tr if r["class"] == c and r["source_platform"] == s) for s in src_keys] for c in CLASSES])
    B = np.array([[sum(1 for r in te if r["class"] == c and r["view_angle"] == v) for v in views] for c in CLASSES])
    NUM["train_by_source"] = {c: dict(zip(src_keys, A[i].tolist())) for i, c in enumerate(CLASSES)}
    NUM["test_by_view"] = {c: dict(zip(views, B[i].tolist())) for i, c in enumerate(CLASSES)}

    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.0))
    for ax, M, cols, vmax, title in (
        (axes[0], A, sources, 10, "Training / CV set (48 clips, 31 person groups)"),
        (axes[1], B, view_lbls, 6, "Independent unseen test set (24 webcam clips)"),
    ):
        ax.imshow(M, cmap=BLUES, vmin=0, vmax=vmax, aspect="auto")
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                col = "white" if M[i, j] > vmax * 0.55 else (RED if M[i, j] == 0 else INK)
                ax.text(j, i, str(M[i, j]), ha="center", va="center", fontsize=9.5,
                        color=col, fontweight="bold")
        ax.set_xticks(range(len(cols)), cols)
        ax.set_yticks(range(3), CLASSES if ax is axes[0] else [])
        ax.grid(False)
        ax.tick_params(length=0)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_title(title, loc="left")
    fig.suptitle("Figure 1. Dataset composition: Clap has 0 upper-body webcam training clips (framing asymmetry)",
                 x=0.01, ha="left", fontsize=10, fontweight="bold", y=1.03)
    save(fig, "fig1_dataset.png")


# ------------------------------------------------------------------ Fig 2: Causal Progression (Exp 0 -> Exp 7)
def fig2_progression():
    M = {e: metrics(e) for e in EXPS}
    x = np.arange(len(EXPS))
    fig, ax = plt.subplots(figsize=(9.8, 4.0))

    for key, color, label, va_pos in (
        ("clip_acc", C1, "Clip accuracy (48 clips, 5-fold CV)", "bottom"),
        ("window_macro_f1", C2, "Window macro-F1 (5-fold CV)", "top"),
    ):
        mean = np.array([M[e]["metrics"][key]["mean"] for e in EXPS])
        std = np.array([M[e]["metrics"][key]["std"] for e in EXPS])
        for i, e in enumerate(EXPS):
            ss = [s[key] for s in M[e]["per_seed"]]
            ax.scatter(np.full(len(ss), x[i] - 0.14), ss, s=16, color=color, alpha=0.4, linewidths=0, zorder=2)
        ax.errorbar(x, mean, yerr=std, color=color, lw=2.2, marker="o", ms=7, capsize=3,
                    markeredgecolor="white", markeredgewidth=1.2, label=label, zorder=4)
        for i, m in enumerate(mean):
            dy = std[i] + 0.010 if va_pos == "bottom" else -(std[i] + 0.012)
            ax.text(x[i] + 0.05, m + dy, f"{m:.3f}", ha="left", va=va_pos, fontsize=8, color=INK, fontweight="bold")

    ub = [M[e]["diagnostics"]["clip_acc_by_framing"]["upper_body"]["clip_acc"] for e in EXPS]
    ax.plot(x, ub, color=C3, lw=1.8, ls="--", marker="s", ms=5.5, markeredgecolor="white",
            label="Upper-body webcam clip acc (Smart-TV, n=16)", zorder=3)

    ax.set_xticks(x, [EXP_SHORT[e] for e in EXPS])
    ax.set_ylim(0.58, 1.05)
    ax.set_ylabel("Score (5-fold person-level CV, 3 seeds)")
    ax.legend(loc="lower right")
    ax.set_title("Figure 2. Causal experiment progression (Exp 0 -> Exp 7): single-variable ablation on 5-fold CV", loc="left")
    save(fig, "fig2_progression.png")
    NUM["progression"] = {
        e: {
            "window_acc": round(M[e]["metrics"]["window_acc"]["mean"], 4),
            "window_macro_f1": round(M[e]["metrics"]["window_macro_f1"]["mean"], 4),
            "window_f1_std": round(M[e]["metrics"]["window_macro_f1"]["std"], 4),
            "clip_acc": round(M[e]["metrics"]["clip_acc"]["mean"], 4),
            "clip_acc_std": round(M[e]["metrics"]["clip_acc"]["std"], 4),
            "upper_body_acc": M[e]["diagnostics"]["clip_acc_by_framing"]["upper_body"]["clip_acc"],
            "gap": round(M[e]["metrics"]["gap_train_minus_val"], 4),
        } for e in EXPS
    }


# ------------------------------------------------------------------ Fig 3: Overfitting & Learning Curves
def fig3_overfitting():
    M = {e: metrics(e) for e in EXPS}
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 3.6), gridspec_kw={"width_ratios": [1.1, 1.25]})

    ax = axes[0]
    x = np.arange(len(EXPS))
    tr = [M[e]["metrics"]["train_acc"]["mean"] for e in EXPS]
    va = [M[e]["metrics"]["window_acc"]["mean"] for e in EXPS]
    for i in x:
        ax.plot([i, i], [va[i], tr[i]], color="#bdbdbd", lw=2, zorder=1)
        ax.text(i, (tr[i] + va[i]) / 2, f" {tr[i]-va[i]:.2f}", fontsize=7.5, color=INK2, va="center", ha="left")
    ax.scatter(x, tr, color=C1, s=46, zorder=3, edgecolor="white", label="Train accuracy")
    ax.scatter(x, va, color=C2, s=46, zorder=3, edgecolor="white", label="Validation accuracy (window)")
    ax.set_xticks(x, [f"E{i}" for i in range(len(EXPS))])
    ax.set_ylim(0.75, 1.03)
    ax.set_xlim(-0.5, len(EXPS) - 0.3)
    ax.set_ylabel("Accuracy")
    ax.legend(loc="lower right")
    ax.set_title("Train vs. validation gap (last epoch)", loc="left")

    ax = axes[1]
    for e, color, name in (
        ("exp0", C1, "Exp 0 ActionMLP (388K params)"),
        ("exp3", C3, "Exp 3 TemporalCNN-GAP (33K params)"),
        ("exp7", C2, "Exp 7 Final TPP+Vel+Cosine (44K params)"),
    ):
        c = json.load(open(RES / e / "curves.json"))
        ep = np.arange(1, len(c["train_acc"]) + 1)
        ax.plot(ep, c["train_acc"], color=color, lw=1.1, alpha=0.35, ls="--")
        ax.plot(ep, c["val_acc"], color=color, lw=2.1, label=name)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Window accuracy")
    ax.set_ylim(0.35, 1.03)
    ax.legend(loc="lower right", fontsize=8)
    ax.set_title("Learning curves (5 folds x 3 seeds; dashed = train)", loc="left")
    fig.suptitle("Figure 3. Parameter efficiency (8.7x smaller) and smoother convergence with CosineAnnealingLR",
                 x=0.01, ha="left", fontsize=10, fontweight="bold", y=1.03)
    save(fig, "fig3_overfitting.png")


# ------------------------------------------------------------------ Fig 4: Per-class Window F1
def fig4_per_class():
    M = {e: metrics(e) for e in EXPS}
    x = np.arange(len(EXPS))
    fig, ax = plt.subplots(figsize=(8.8, 3.6))
    for c in CLASSES:
        v = [M[e]["metrics"]["per_class_f1"][c] for e in EXPS]
        ax.plot(x, v, color=CLASS_COLOR[c], lw=2.2, marker="o", ms=7, markeredgecolor="white", markeredgewidth=1.2, label=c)
        ax.annotate(f"{v[0]:.2f}", (x[0], v[0]), textcoords="offset points", xytext=(-10, 0), ha="right", va="center", fontsize=8, color=INK2)
        dy_end = 7 if c == "Swipe-Left" else (-8 if c == "Swipe-Right" else 0)
        ax.annotate(f"{c} {v[-1]:.3f}", (x[-1], v[-1]), textcoords="offset points", xytext=(8, dy_end), va="center", fontsize=8, color=INK, fontweight="bold")
    ax.axvline(3, color="#cccccc", ls=":", lw=1.2)
    ax.text(3.05, 0.67, "Exp 3 GAP drops\ndirectional Swipes;\nExp 4 TPP recovers", fontsize=7.5, color=INK2)
    ax.set_xticks(x, [EXP_SHORT[e] for e in EXPS])
    ax.set_xlim(-0.6, len(EXPS) + 0.55)
    ax.set_ylim(0.64, 1.02)
    ax.set_ylabel("Window F1 (mean over 3 seeds)")
    ax.legend(loc="lower right", ncol=3)
    ax.set_title("Figure 4. Per-class window F1 across Exp 0 -> Exp 7: TPP + velocity lift both Swipe directions", loc="left")
    save(fig, "fig4_per_class_f1.png")


# ------------------------------------------------------------------ Fig 5: CV Confusion Matrices (Exp 0, 3, 7)
def fig5_cv_confusion():
    fig, axes = plt.subplots(1, 3, figsize=(10.6, 3.4), gridspec_kw={"wspace": 0.14})
    for idx, (ax, e, title) in enumerate((
        (axes[0], "exp0", "Exp 0 Baseline (87 win)"),
        (axes[1], "exp3", "Exp 3 CNN-GAP (179 win)"),
        (axes[2], "exp7", "Exp 7 Final TPP+Vel (179 win)"),
    )):
        cm = np.array(metrics(e)["diagnostics"]["confusion_window"])
        annotate_cm(ax, cm, CLASSES, title, show_ylabel=(idx == 0))
    fig.suptitle("Figure 5. Out-of-fold CV confusion (window-level, seed-averaged): GAP -> TPP resolves directional flips",
                 x=0.01, ha="left", fontsize=10, fontweight="bold", y=1.03)
    save(fig, "fig5_cv_confusion.png")


# ------------------------------------------------------------------ Fig 6: Independent Test Performance Breakdown
def fig6_test_comparison():
    tm = json.load(open(RES / "test_eval/test_metrics.json"))
    b, f = tm["baseline_exp0"], tm["final_exp7"]

    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.6))

    # Left: Per-class recall on unseen test clips
    ax = axes[0]
    b_cm = np.array(b["confusion_clip"])
    f_cm = np.array(f["confusion_clip"])
    b_rec = np.diag(b_cm) / b_cm.sum(1)
    f_rec = np.diag(f_cm) / f_cm.sum(1)
    x = np.arange(3)
    w = 0.34
    ax.bar(x - w / 2, b_rec, w, color="#9fb3c8", label=f"Baseline Exp 0 (Clip {b['clip_acc']:.1%}, Win {b['window_acc']:.1%})")
    ax.bar(x + w / 2, f_rec, w, color=C1, label=f"Frozen Final Exp 7 (Clip {f['clip_acc']:.1%}, Win {f['window_acc']:.1%})")
    for i in range(3):
        ax.text(x[i] - w / 2, b_rec[i] + 0.03, f"{b_rec[i]:.0%}\n({b_cm[i,i]}/{b_cm[i].sum()})", ha="center", va="bottom", fontsize=8)
        ax.text(x[i] + w / 2, f_rec[i] + 0.03, f"{f_rec[i]:.0%}\n({f_cm[i,i]}/{f_cm[i].sum()})", ha="center", va="bottom", fontsize=8, fontweight="bold")
    ax.set_xticks(x, CLASSES)
    ax.set_ylim(0, 1.40)
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_ylabel("Unseen test clip recall")
    ax.legend(loc="upper left", fontsize=8)
    ax.set_title("Per-class recall (24 unseen direct-filmed clips)", loc="left")

    # Right: Accuracy by camera angle
    ax = axes[1]
    views = ["front_0", "oblique_35", "oblique_55"]
    vlbls = ["Front 0°\n(n=12)", "Oblique 35°\n(n=10)", "Hard 55°\n(n=2)"]
    bv = [b["clip_acc_by_view"][v]["clip_acc"] for v in views]
    fv = [f["clip_acc_by_view"][v]["clip_acc"] for v in views]
    ax.bar(x - w / 2, bv, w, color="#9fb3c8", label="Baseline Exp 0")
    ax.bar(x + w / 2, fv, w, color=C2, label="Frozen Final Exp 7")
    for i in range(3):
        ax.text(x[i] - w / 2, bv[i] + 0.03, f"{bv[i]:.0%}", ha="center", va="bottom", fontsize=8)
        ax.text(x[i] + w / 2, fv[i] + 0.03, f"{fv[i]:.0%}", ha="center", va="bottom", fontsize=8, fontweight="bold")
    ax.set_xticks(x, vlbls)
    ax.set_ylim(0, 1.22)
    ax.set_ylabel("Unseen test clip accuracy")
    ax.legend(loc="upper left", fontsize=8)
    ax.set_title("Generalization by camera angle (yaw alignment effect)", loc="left")

    fig.suptitle("Figure 6. Independent unseen test evaluation: Swipes jump (+43%p / +50%p) & oblique 55° hits 100%, while Clap shifts",
                 x=0.01, ha="left", fontsize=10, fontweight="bold", y=1.03)
    save(fig, "fig6_test_comparison.png")
    NUM["test_eval"] = {"baseline": b, "final": f}


# ------------------------------------------------------------------ Fig 7: Failure Analysis #1 — Clap Wrist-Height Domain Shift
def fig7_failure_domain_shift():
    tr = rcsv(ROOT / "data/manifests/video_manifest.csv")
    te = rcsv(ROOT / "data/manifests/test_manifest.csv")

    def collect_xy(paths):
        xs, ys = [], []
        for p in paths:
            pts, vis, t_sec, _ = load_keypoints(p)
            seq, _ = resample_uniform(pts, vis, t_sec, 30.0)
            st = window_starts(len(seq))
            if not st:
                continue
            W = np.stack([seq[s:s + 30] for s in st])
            u = _canonicalize_upper(W)
            lwr, rwr = u[:, :, 4, :], u[:, :, 5, :]
            dist = np.linalg.norm(lwr - rwr, axis=-1).mean(1)
            max_y = np.maximum(lwr[..., 1].mean(1), rwr[..., 1].mean(1))
            xs.extend(dist.tolist())
            ys.extend(max_y.tolist())
        return np.array(xs), np.array(ys)

    tr_clap = collect_xy([ROOT / r["npz_relpath"] for r in tr if r["class"] == "Clap"])
    tr_sw_im = collect_xy([ROOT / r["npz_relpath"] for r in tr if r["source_platform"] == "Smart-TV Gesture (imsparsh)"])
    tr_sw_utd = collect_xy([ROOT / r["npz_relpath"] for r in tr if r["class"] != "Clap" and r["source_platform"] == "UTD-MHAD"])
    te_clap = collect_xy([ROOT / r["npz_relpath"] for r in te if r["class"] == "Clap"])

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 3.9), gridspec_kw={"width_ratios": [1.15, 1.15], "wspace": 0.34})

    # Panel A: Feature distribution scatter
    ax = axes[0]
    ax.scatter(tr_clap[0], tr_clap[1], c=C1, s=28, alpha=0.75, label=f"Train Clap (Full-body UTD/KTH, n={len(tr_clap[0])})")
    ax.scatter(tr_sw_utd[0], tr_sw_utd[1], c="#95a5a6", s=22, alpha=0.45, marker="^", label=f"Train Swipe (UTD Full-body, n={len(tr_sw_utd[0])})")
    ax.scatter(tr_sw_im[0], tr_sw_im[1], c=C2, s=34, alpha=0.80, marker="s", label=f"Train Swipe (Smart-TV Webcam, n={len(tr_sw_im[0])})")
    ax.scatter(te_clap[0], te_clap[1], c=RED, s=42, alpha=0.90, marker="X", edgecolor="white", lw=0.4,
               label=f"TEST Clap (Seated Webcam, n={len(te_clap[0])})")
    ax.axhline(-0.45, color=INK2, ls="--", lw=1.1)
    ax.text(3.1, -0.41, "Spurious y-height boundary", ha="right", va="bottom", fontsize=7.5, color=INK2)
    ax.set_xlabel("Mean inter-wrist distance ||L_WR - R_WR|| (shoulder widths)")
    ax.set_ylabel("Higher wrist height max(L_WR.y, R_WR.y)")
    ax.set_title("A. Wrist-height shortcut: train vs. seated test Clap", loc="left", fontsize=9.2)
    ax.legend(loc="lower right", fontsize=7.2, frameon=True, facecolor="white", framealpha=0.92, edgecolor="#dddddd")

    # Panel B: Temporal trace on test_clap_01_front (smoking gun at 3.0s)
    ax = axes[1]
    pts, vis, t_sec, _ = load_keypoints(ROOT / "data/test_keypoints/Clap/test_clap_01_front.npz")
    seq, _ = resample_uniform(pts, vis, t_sec, 30.0)
    st = window_starts(len(seq))
    W = np.stack([seq[s:s + 30] for s in st])
    u = _canonicalize_upper(W)
    wy = np.maximum(u[:, :, 4, 1].mean(1), u[:, :, 5, 1].mean(1))
    win_t = np.array(st) / 30.0

    wrows = [r for r in rcsv(RES / "test_eval/test_predictions_window.csv")
             if r["model"] == "final_exp7" and r["stem"] == "test_clap_01_front"]
    p_clap = np.array([float(r["p_Clap"]) for r in wrows])

    ax2 = ax.twinx()
    l1 = ax.plot(win_t, wy, color=C2, lw=2.2, marker="o", ms=6, label="Higher wrist height y (shoulder widths)")
    l2 = ax2.plot(win_t, p_clap, color=C1, lw=2.2, marker="s", ms=6, label="Predicted P(Clap)")
    ax.axhline(-0.45, color=INK2, ls=":", lw=1.0)
    ax2.annotate("Hands drop -> P(Clap) jumps to 80%!", xy=(win_t[-1], p_clap[-1]),
                 xytext=(0.55, 0.88), arrowprops=dict(arrowstyle="->", color=C1, lw=1.4),
                 fontsize=8, fontweight="bold", color=C1)
    ax.set_xlabel("Window start time (s) in test_clap_01_front")
    ax.set_ylabel("Wrist height y (shoulder widths)", color=C2)
    ax2.set_ylabel("Predicted P(Clap)", color=C1)
    ax2.set_ylim(-0.05, 1.05)
    ax2.spines["top"].set_visible(False)
    lines = l1 + l2
    ax.legend(lines, [l.get_label() for l in lines], loc="center left", fontsize=7.6)
    ax.set_title("B. Lowering hands at 3.0s activates Clap (80%)", loc="left", fontsize=9.2)

    fig.suptitle("Figure 7. Failure analysis #1: Seated webcam Clap triggers training's full-body vs. webcam wrist-height shortcut",
                 x=0.01, ha="left", fontsize=10, fontweight="bold", y=1.03)
    save(fig, "fig7_failure_domain_shift.png")


# ------------------------------------------------------------------ Fig 8: Failure Analysis #2 — Return-Stroke Reversal
def fig8_return_stroke():
    wrows = [r for r in rcsv(RES / "test_eval/test_predictions_window.csv") if r["model"] == "final_exp7"]
    cases = [
        ("test_sr_04_front", "PASS (Clip P(SR)=66%, Win 75%)"),
        ("test_sr_05_oblique", "MISS (Win 67% OK, Clip avg P(SL)=52.5%)"),
        ("test_sr_08_hard_oblique", "PASS Hard 55° (Clip P(SR)=84%, Win 100%)"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(11.4, 3.3), sharey=True)
    for ax, (stem, subtitle) in zip(axes, cases):
        rs = [r for r in wrows if r["stem"] == stem]
        t = [float(r["start_s"]) for r in rs]
        psr = [float(r["p_Swipe-Right"]) for r in rs]
        psl = [float(r["p_Swipe-Left"]) for r in rs]
        ax.plot(t, psr, color=C3, lw=2.2, marker="o", ms=6, label="P(Swipe-Right) [GT]")
        ax.plot(t, psl, color=C2, lw=1.8, ls="--", marker="x", ms=6, label="P(Swipe-Left)")
        ax.axhline(0.5, color="#aaaaaa", ls=":", lw=1.0)
        ax.set_xlabel("Window start (s)")
        ax.set_ylim(-0.05, 1.08)
        ax.set_title(f"{stem}\n{subtitle}", loc="left", fontsize=8.5)
    axes[0].set_ylabel("Window probability")
    axes[0].legend(loc="lower left", fontsize=7.5)
    fig.suptitle("Figure 8. Failure analysis #2: Right-hand Swipe-Right succeeds even at 55°, but return strokes flip clip mean",
                 x=0.01, ha="left", fontsize=10, fontweight="bold", y=1.04)
    save(fig, "fig8_handedness_return_stroke.png")


# ------------------------------------------------------------------ Write 4-element experiments.md
def write_experiments_md():
    M = {e: metrics(e) for e in EXPS}
    rows = [
        ("exp0", "제공 베이스라인 성능 확인 필요 (프레임레이트 `15/25 fps` 혼재, `33`관절 `99`차원)",
         "Baseline: `raw` fps, `30×99`, `ActionMLP` (`388K` params)",
         f"Win F1 `{M['exp0']['metrics']['window_macro_f1']['mean']:.3f}±{M['exp0']['metrics']['window_macro_f1']['std']:.3f}`, Clip `{M['exp0']['metrics']['clip_acc']['mean']:.3f}` (상반신 웹캠 `68.8%`)",
         "전신(`96.9%`)과 상반신 웹캠(`68.8%`) 격차가 28%p에 달하며, `15 fps` 30프레임=`2.0s`라 `30 fps` 웹캠과 시간 축 불일치 → `30 Hz` 통일 필요"),
        ("exp1", "소스별 FPS 차이(`15/25 fps` vs 테스트 `30 fps`) 및 클래스별 윈도우 수 불균형(`[45,21,21]`)",
         "`raw → r30` (`30 Hz` PTS 리샘플링, `1.0 s` 윈도우 통일)",
         f"Win F1 `{M['exp1']['metrics']['window_macro_f1']['mean']:.3f}` (`-0.069`), Clip `{M['exp1']['metrics']['clip_acc']['mean']:.3f}` (웹캠 `62.5%`, `SL→SR` `20`건)",
         "기각 아닌 필수 전처리 진단: `1.0 s` 분할 시 상반신 영상의 화면 밖 하체(`23~32`) 가상 좌표 노이즈가 노출됨 → 하체 제거 + 어깨 기준 정규화 필요"),
        ("exp2", "`r30`에서 화면 밖 골반 원점·하체 가상 좌표로 인해 상반신 웹캠 정확도 `62.5%`로 저하",
         "`xyz(30×99) → upper_norm(30×36)` (상반신 `12`관절 `11..22`, 어깨 중심·어깨너비 스케일·yaw 정렬)",
         f"Win F1 `{M['exp2']['metrics']['window_macro_f1']['mean']:.3f}` (`+0.112`), Clip `{M['exp2']['metrics']['clip_acc']['mean']:.3f}` (전신 `100%`, 웹캠 `87.5%`)",
         "프레이밍 노이즈 제거로 대폭 개선; 그러나 Flatten `ActionMLP`(`147K`)는 시간 이동 불변성이 없고 과적합 여지(`gap 0.073`) → 1D Temporal CNN 전환"),
        ("exp3", "Flatten MLP(`147K`)의 시간축 위치 의존 및 파라미터 비효율 완화",
         "`ActionMLP → 1D Temporal CNN (GAP)` (`32.6K` params)",
         f"Win F1 `{M['exp3']['metrics']['window_macro_f1']['mean']:.3f}` (`-0.021`), Clip `{M['exp3']['metrics']['clip_acc']['mean']:.3f}` (오류 `3/3`건 전부 `SL↔SR`)",
         "핵심 구조 진단: `Clap` F1은 `0.983`으로 상승하고 `Swipe↔Clap` 오류가 사라졌으나, `GAP(1)`가 시작→종료 시간 순서를 평균 내어 좌우 스와이프 방향성 손실"),
        ("exp4", "`Exp 3`의 잔여 클립 오류 100%(`3/3`)가 `GAP`의 시간 순서 소실로 인한 `SL↔SR` 반전",
         "아키텍처 수정: `GAP(1) → Temporal Pyramid Pooling (1+2 bins)` (`+384` params만 추가)",
         f"Win F1 `{M['exp4']['metrics']['window_macro_f1']['mean']:.3f}` (`+0.028`), Clip `{M['exp4']['metrics']['clip_acc']['mean']:.3f}` (웹캠 `93.8%`, `gap 0.051`)",
         "단 `384`개 파라미터 추가로 `Exp 2`/`Exp 3`를 모두 상회하며 시간 순서 복원 입증 → 방향성 신호를 더 직접 주기 위해 1차 속도 `Δp` 추가"),
        ("exp5", "짧은 `1.0 s` 윈도우 중간 구간에서 절대 위치만으로 좌/우 스와이프 경계(`6`건) 잔존",
         "특징 물리량 추가: `upper_norm(30×36) → upper_vel(30×72)` (위치 + 1차 프레임 차분 `Δp`)",
         f"Win F1 `{M['exp5']['metrics']['window_macro_f1']['mean']:.3f}` (`+0.011`), Clip `{M['exp5']['metrics']['clip_acc']['mean']:.3f}` (seed std `0.020→0.016`)",
         "부호 있는 손목 속도(`Δx<0` vs `Δx>0`)가 모든 프레임에서 방향 대비를 제공; 단 학습셋 스와이프 100%가 왼손(`L_WR`) 편향 → 오른손 일반화 필요"),
        ("exp6", "학습셋 `Swipe` 100%가 `L_WR` 편향 → 실제 웹캠 사용자의 오른손(`R_WR`) 스와이프 일반화 불가",
         "도메인 특화 증강: 학습 fold 한정 좌우 미러 + 방향 라벨 스왑 (`Swipe-Left ↔ Swipe-Right`, `Clap` 유지)",
         f"Win F1 `{M['exp6']['metrics']['window_macro_f1']['mean']:.3f}`, Clip `{M['exp6']['metrics']['clip_acc']['mean']:.3f}`, **웹캠 `100.0%`**, `gap 0.049`(최소)",
         "웹캠 정확도 `100%` 달성 및 양손 불변성 확보; 단 2배 데이터·양손 표현 학습 중 고정 LR(`1e-3`)로 말기 진동 → 학습률 스케줄 안정화 필요"),
        ("exp7", "`Exp 6`의 2배 증강 데이터에서 고정 LR 말기 진동 및 seed 편차(`±0.014`) 해소",
         "하이퍼파라미터 안정화: 고정 `Adam(1e-3) → CosineAnnealingLR(1e-3 → 0)`",
         f"**Win F1 `{M['exp7']['metrics']['window_macro_f1']['mean']:.3f}±{M['exp7']['metrics']['window_macro_f1']['std']:.3f}`**, **Clip `{M['exp7']['metrics']['clip_acc']['mean']:.3f}`**, 웹캠 **`100.0%`**",
         "**최종 모델 동결 (`final_model.pth`)**: 베이스라인 대비 Win F1 `+0.062`, Clip `+0.097`, seed std `-55%`, 파라미터 **8.7배 축소(`44.5K`)**"),
    ]
    lines = [
        "# Causal Experiment Log (5-Fold Person-Level CV × 3 Seeds)",
        "",
        "| Exp | 1. 진단 (Diagnosis) | 2. 바꾼 것 (1가지) | 3. 결과 (5-Fold CV) | 4. 해석 및 다음 단계 |",
        "|---|---|---|---|---|",
    ]
    for e, d, c, r, i in rows:
        lines.append(f"| **{e}** | {d} | {c} | {r} | {i} |")
    (RES / "experiments.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("  wrote results/experiments.md")


def main():
    fig1_dataset()
    fig2_progression()
    fig3_overfitting()
    fig4_per_class()
    fig5_cv_confusion()
    fig6_test_comparison()
    fig7_failure_domain_shift()
    fig8_return_stroke()
    write_experiments_md()
    with open(FIG / "analysis_numbers.json", "w", encoding="utf-8") as f:
        json.dump(NUM, f, indent=2, ensure_ascii=False)
    print("Done! All 8 figures + analysis_numbers.json + experiments.md generated.")


if __name__ == "__main__":
    main()
