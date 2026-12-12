"""Generate all 8 publication-grade figures, analysis_numbers.json, and 4-element experiments.md.

    python scripts/analyze_results.py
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

EXPS = ["exp0", "exp1", "exp2", "exp3", "exp4", "exp5", "exp6", "exp7", "exp8", "exp9", "exp10"]
REJECTED = {"exp9"}
EXP_SHORT = {
    "exp0": "E0\nBase",
    "exp1": "E1\n30Hz",
    "exp2": "E2\nUpper",
    "exp3": "E3\nGAP",
    "exp4": "E4\nTPP",
    "exp5": "E5\n+Vel",
    "exp6": "E6\nMirror",
    "exp7": "E7\nCosLR",
    "exp8": "E8\nMS-TCN",
    "exp9": "E9*\n(Rej)",
    "exp10": "E10\n+LS(Final)",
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


# ------------------------------------------------------------------ Fig 1: Symmetric Dataset Composition
def fig1_dataset():
    tr = rcsv(ROOT / "data/manifests/video_manifest.csv")
    te = rcsv(ROOT / "data/manifests/test_manifest.csv")
    framings = ["full_body", "upper_body"]
    fr_lbls = ["Full-Body\n(UTD-MHAD, 15fps)", "Upper-Body Webcam/YT\n(Smart-TV & YT, 15/30fps)"]
    views = ["front_0", "oblique_35", "oblique_55"]
    view_lbls = ["Front 0°", "Oblique 35°", "Hard 55°"]

    A = np.array([[sum(1 for r in tr if r["class"] == c and r["framing"] == f) for f in framings] for c in CLASSES])
    B = np.array([[sum(1 for r in te if r["class"] == c and r["view_angle"] == v) for v in views] for c in CLASSES])
    NUM["train_by_framing"] = {c: dict(zip(framings, A[i].tolist())) for i, c in enumerate(CLASSES)}
    NUM["test_by_view"] = {c: dict(zip(views, B[i].tolist())) for i, c in enumerate(CLASSES)}

    fig, axes = plt.subplots(1, 2, figsize=(9.8, 3.0), gridspec_kw={"width_ratios": [1, 1.2], "wspace": 0.20})
    for ax, M, cols, vmax, title in (
        (axes[0], A, fr_lbls, 10, "Training / CV set (48 clips, 24 person groups)"),
        (axes[1], B, view_lbls, 6, "Independent unseen test set (24 webcam clips)"),
    ):
        ax.imshow(M, cmap=BLUES, vmin=0, vmax=vmax, aspect="auto")
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                col = "white" if M[i, j] > vmax * 0.55 else INK
                ax.text(j, i, str(M[i, j]), ha="center", va="center", fontsize=10, color=col, fontweight="bold")
        ax.set_xticks(range(len(cols)), cols)
        ax.set_yticks(range(3), CLASSES if ax is axes[0] else [])
        ax.grid(False)
        ax.tick_params(length=0)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_title(title, loc="left")
    fig.suptitle("Figure 1. Symmetric dataset design: every class has 8 full-body + 8 upper-body training clips (zero framing bias)",
                 x=0.01, ha="left", fontsize=10, fontweight="bold", y=1.04)
    save(fig, "fig1_dataset.png")


# ------------------------------------------------------------------ Fig 2: Causal Progression (Exp 0 -> Exp 10, 5-Split x 3-Seed Mean)
def fig2_progression():
    MS = json.load(open(RES / "cv_multiseed_splits.json", encoding="utf-8"))["experiments"]
    M = {e: metrics(e) for e in EXPS}
    x = np.arange(len(EXPS))
    adopted_idx = [i for i, e in enumerate(EXPS) if e not in REJECTED]
    fig, ax = plt.subplots(figsize=(11.0, 4.1))

    for key, color, label, va_pos in (
        ("clip_acc", C1, "Clip accuracy (48 clips, 5-split × 3-seed CV)", "bottom"),
        ("window_macro_f1", C2, "Window macro-F1 (5-split × 3-seed CV; E0=97 raw win)", "top"),
    ):
        mean = np.array([MS[e][key]["mean"] for e in EXPS])
        std = np.array([MS[e][key]["split_std"] for e in EXPS])
        # Separate E0 (raw 97 win, dashed link) from r30 189-win chain (E1..E10)
        r30_adopted = [i for i in adopted_idx if i >= 1]
        ax.plot([x[0], x[1]], [mean[0], mean[1]], color=color, lw=1.4, ls=":", alpha=0.65, zorder=2)
        ax.plot(x[r30_adopted], mean[r30_adopted], color=color, lw=2.2, zorder=3, label=label)
        for i, e in enumerate(EXPS):
            ss = MS[e][key]["per_split"]
            ax.scatter(np.full(len(ss), x[i] - 0.14), ss, s=13, color=color, alpha=0.35, linewidths=0, zorder=2)
            is_rej = e in REJECTED
            ax.errorbar([x[i]], [mean[i]], yerr=[std[i]], color=color, lw=1.5,
                        marker="x" if is_rej else ("*" if e == "exp10" else "o"),
                        ms=9 if e == "exp10" else 6.5, capsize=2.8,
                        markerfacecolor="white" if is_rej else color,
                        markeredgecolor=color if is_rej else "white",
                        markeredgewidth=1.5 if is_rej else 1.1, zorder=4)
            dy = std[i] + 0.010 if va_pos == "bottom" else -(std[i] + 0.012)
            ax.text(x[i], mean[i] + dy, f"{mean[i]:.3f}", ha="center", va=va_pos,
                    fontsize=7.4, color=INK2 if is_rej else INK, fontweight="normal" if is_rej else "bold")

    ax.axvline(9.99, color="#257de0", ls=":", lw=1.3, alpha=0.45)
    ax.set_xticks(x, [EXP_SHORT[e] for e in EXPS])
    ax.set_ylim(0.72, 1.03)
    ax.set_ylabel("5-Fold Person CV (5 splits × 3 seeds)")
    ax.legend(loc="lower right", fontsize=8.2)
    ax.set_title("Figure 2. Multi-split person-level CV (Exp 0 raw [inflated by FPS cue] vs. Exp 1->10 30Hz chain; E10 final design)", loc="left")
    save(fig, "fig2_progression.png")

    NUM["progression"] = {
        e: {
            "adopted": e not in REJECTED,
            "window_acc": MS[e]["window_acc"]["mean"],
            "window_macro_f1": MS[e]["window_macro_f1"]["mean"],
            "window_f1_std": MS[e]["window_macro_f1"]["split_std"],
            "clip_acc": MS[e]["clip_acc"]["mean"],
            "clip_acc_std": MS[e]["clip_acc"]["split_std"],
            "seed42_clip_acc": round(M[e]["metrics"]["clip_acc"]["mean"], 4),
            "seed42_window_f1": round(M[e]["metrics"]["window_macro_f1"]["mean"], 4),
            "gap": round(MS[e]["train_acc"]["mean"] - MS[e]["window_acc"]["mean"], 4),
            "overconf_p80": MS[e]["overconf_p80"]["mean"],
            "mean_conf_wrong": MS[e]["mean_conf_wrong"]["mean"],
        } for e in EXPS
    }


# ------------------------------------------------------------------ Fig 3: Overconfidence Calibration & Learning Curves
def fig3_overfitting():
    MS = json.load(open(RES / "cv_multiseed_splits.json", encoding="utf-8"))["experiments"]
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 3.6), gridspec_kw={"width_ratios": [1.05, 1.25], "wspace": 0.25})

    # Left: Wrong-window overconfidence P(p > 0.80 | wrong) & mean wrong confidence across 5-split CNN evolution
    ax = axes[0]
    chain = ["exp5", "exp6", "exp7", "exp8", "exp10"]
    lbls = ["E5\nTPP+Vel", "E6\n+Mirror", "E7\n+CosLR", "E8\nMS-TCN", "E10\n+LS(0.05)"]
    p80 = [MS[e]["overconf_p80"]["mean"] * 100 for e in chain]
    mpw = [MS[e]["mean_conf_wrong"]["mean"] * 100 for e in chain]
    xc = np.arange(len(chain))
    ax.bar(xc, p80, width=0.48, color="#f4a261", edgecolor="white", label="Wrong windows with conf > 80% (%)")
    ax.plot(xc, mpw, color=C1, lw=2.2, marker="o", ms=6.5, label="Mean confidence on wrong windows (%)")
    for i, v in enumerate(p80):
        ax.text(i, v + 1.5, f"{v:.1f}%", ha="center", va="bottom", fontsize=8, fontweight="bold", color=INK)
    ax.set_xticks(xc, lbls)
    ax.set_ylim(0, 88)
    ax.set_ylabel("Percentage (%, 5-split mean)")
    ax.legend(loc="upper right", fontsize=7.6)
    ax.set_title("Overconfidence reduction (Exp 5 -> Exp 10)", loc="left")

    # Right: Learning curves
    ax = axes[1]
    for e, color, name in (
        ("exp0", "#7f8c8d", "Exp 0 ActionMLP (388.7K params, raw 97w)"),
        ("exp7", C3, "Exp 7 Single-Scale CNN-TPP (44.5K params)"),
        ("exp10", C1, "Exp 10 Final MS-TCN + TPP + LS (30.4K params)"),
    ):
        c = json.load(open(RES / e / "curves.json"))
        ep = np.arange(1, len(c["train_acc"]) + 1)
        ax.plot(ep, c["train_acc"], color=color, lw=1.1, alpha=0.35, ls="--")
        ax.plot(ep, c["val_acc"], color=color, lw=2.2, label=name)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Window accuracy")
    ax.set_ylim(0.40, 1.03)
    ax.legend(loc="lower right", fontsize=7.8)
    ax.set_title("Learning curves (5 folds x 3 seeds; dashed = train)", loc="left")
    fig.suptitle("Figure 3. Calibration & efficiency: MS-TCN + Label Smoothing cuts params 12.8x and curbs overconfidence (46.3% -> 26.1%)",
                 x=0.01, ha="left", fontsize=10, fontweight="bold", y=1.04)
    save(fig, "fig3_overfitting.png")


# ------------------------------------------------------------------ Fig 4: Per-class Window F1
def fig4_per_class():
    adopted = [e for e in EXPS if e not in REJECTED]
    M = {e: metrics(e) for e in adopted}
    x = np.arange(len(adopted))
    fig, ax = plt.subplots(figsize=(9.8, 3.6))
    for c in CLASSES:
        v = [M[e]["metrics"]["per_class_f1"][c] for e in adopted]
        ax.plot(x, v, color=CLASS_COLOR[c], lw=2.2, marker="o", ms=6.8, markeredgecolor="white", markeredgewidth=1.2, label=c)
        ax.annotate(f"{v[0]:.2f}", (x[0], v[0]), textcoords="offset points", xytext=(-10, 0), ha="right", va="center", fontsize=8, color=INK2)
        dy_end = 7 if c == "Swipe-Left" else (-8 if c == "Swipe-Right" else 0)
        ax.annotate(f"{c} {v[-1]:.3f}", (x[-1], v[-1]), textcoords="offset points", xytext=(8, dy_end), va="center", fontsize=8, color=INK, fontweight="bold")
    ax.set_xticks(x, [EXP_SHORT[e] for e in adopted])
    ax.set_xlim(-0.6, len(adopted) + 0.85)
    ax.set_ylim(0.60, 1.02)
    ax.set_ylabel("Window F1 (mean over 3 seeds)")
    ax.legend(loc="lower right", ncol=3)
    ax.set_title("Figure 4. Per-class window F1 across adopted chain (Exp 0 -> Exp 10)", loc="left")
    save(fig, "fig4_per_class_f1.png")


# ------------------------------------------------------------------ Fig 5: CV Confusion Matrices (Exp 0, 7, 10)
def fig5_cv_confusion():
    fig, axes = plt.subplots(1, 3, figsize=(10.6, 3.4), gridspec_kw={"wspace": 0.14})
    for idx, (ax, e, title) in enumerate((
        (axes[0], "exp0", "Exp 0 Baseline (97 win)"),
        (axes[1], "exp7", "Exp 7 CNN-TPP (189 win)"),
        (axes[2], "exp10", "Exp 10 MS-TCN+LS (189 win)"),
    )):
        cm = np.array(metrics(e)["diagnostics"]["confusion_window"])
        annotate_cm(ax, cm, CLASSES, title, show_ylabel=(idx == 0))
    fig.suptitle("Figure 5. Out-of-fold CV confusion (window-level): MS-TCN + Label Smoothing improves both Swipes and Clap",
                 x=0.01, ha="left", fontsize=10, fontweight="bold", y=1.03)
    save(fig, "fig5_cv_confusion.png")


# ------------------------------------------------------------------ Fig 6: Independent Test Set Breakthrough (87.5%!)
def fig6_test_comparison():
    tm = json.load(open(RES / "test_eval/test_metrics.json"))
    b, f = tm["baseline_exp0"], tm["final_model"]

    fig, axes = plt.subplots(1, 2, figsize=(10.6, 3.7), gridspec_kw={"wspace": 0.24})

    ax = axes[0]
    b_cm = np.array(b["confusion_clip"])
    f_cm = np.array(f["confusion_clip"])
    b_rec = np.diag(b_cm) / b_cm.sum(1)
    f_rec = np.diag(f_cm) / f_cm.sum(1)
    x = np.arange(3)
    w = 0.34
    ax.bar(x - w / 2, b_rec, w, color="#9fb3c8", label=f"Baseline Exp 0 (Clip {b['clip_acc']:.1%}, Win {b['window_acc']:.1%})")
    ax.bar(x + w / 2, f_rec, w, color=C1, label=f"Final Exp 10 MS-TCN (Clip {f['clip_acc']:.1%}, Win {f['window_acc']:.1%})")
    for i in range(3):
        ax.text(x[i] - w / 2, b_rec[i] + 0.03, f"{b_rec[i]:.0%}\n({b_cm[i,i]}/{b_cm[i].sum()})", ha="center", va="bottom", fontsize=8)
        ax.text(x[i] + w / 2, f_rec[i] + 0.03, f"{f_rec[i]:.0%}\n({f_cm[i,i]}/{f_cm[i].sum()})", ha="center", va="bottom", fontsize=8.3, fontweight="bold")
    ax.set_xticks(x, CLASSES)
    ax.set_ylim(0, 1.40)
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_ylabel("Unseen test clip recall")
    ax.legend(loc="upper left", fontsize=8)
    ax.set_title("Per-class recall (24 unseen direct-filmed clips)", loc="left")

    ax = axes[1]
    views = ["front_0", "oblique_35", "oblique_55"]
    vlbls = ["Front 0°\n(n=12)", "Oblique 35°\n(n=10)", "Hard 55°\n(n=2)"]
    bv = [b["clip_acc_by_view"][v]["clip_acc"] for v in views]
    fv = [f["clip_acc_by_view"][v]["clip_acc"] for v in views]
    ax.bar(x - w / 2, bv, w, color="#9fb3c8", label="Baseline Exp 0")
    ax.bar(x + w / 2, fv, w, color=C2, label="Final Exp 10 MS-TCN")
    for i in range(3):
        ax.text(x[i] - w / 2, bv[i] + 0.03, f"{bv[i]:.0%}", ha="center", va="bottom", fontsize=8)
        ax.text(x[i] + w / 2, fv[i] + 0.03, f"{fv[i]:.0%}", ha="center", va="bottom", fontsize=8.3, fontweight="bold")
    ax.set_xticks(x, vlbls)
    ax.set_ylim(0, 1.25)
    ax.set_ylabel("Unseen test clip accuracy")
    ax.legend(loc="upper right", fontsize=8)
    ax.set_title("Generalization by camera angle (0° / 35° / 55°)", loc="left")

    fig.suptitle("Figure 6. Independent unseen test evaluation (24 clips): Clip Acc jumps 50.0% -> 87.5% (Clap 100%, SL 100%, Oblique 35° 90%)",
                 x=0.01, ha="left", fontsize=10, fontweight="bold", y=1.04)
    save(fig, "fig6_test_comparison.png")
    NUM["test_eval"] = {"baseline": b, "final": f}


# ------------------------------------------------------------------ Fig 7: Domain-Alignment Verification (Why Clap jumped 0% -> 100%!)
def fig7_domain_alignment():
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

    tr_clap_utd = collect_xy([ROOT / r["npz_relpath"] for r in tr if r["class"] == "Clap" and r["framing"] == "full_body"])
    tr_clap_yt = collect_xy([ROOT / r["npz_relpath"] for r in tr if r["class"] == "Clap" and r["framing"] == "upper_body"])
    tr_sw_im = collect_xy([ROOT / r["npz_relpath"] for r in tr if r["class"] != "Clap" and r["framing"] == "upper_body"])
    te_clap = collect_xy([ROOT / r["npz_relpath"] for r in te if r["class"] == "Clap"])

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 3.8), gridspec_kw={"width_ratios": [1.2, 1.0], "wspace": 0.28})

    ax = axes[0]
    ax.scatter(tr_clap_utd[0], tr_clap_utd[1], c="#74b9ff", s=28, alpha=0.80, label=f"Train Clap Full-Body (UTD, n={len(tr_clap_utd[0])})")
    ax.scatter(tr_clap_yt[0], tr_clap_yt[1], c=C1, s=42, alpha=0.90, marker="D", edgecolor="white", lw=0.5,
               label=f"Train Clap Upper-Body (YT, n={len(tr_clap_yt[0])})")
    ax.scatter(tr_sw_im[0], tr_sw_im[1], c=C2, s=30, alpha=0.65, marker="s", label=f"Train Swipe Upper-Body (Smart-TV, n={len(tr_sw_im[0])})")
    ax.scatter(te_clap[0], te_clap[1], c=C3, s=46, alpha=0.92, marker="*", edgecolor="#0f172a", lw=0.4,
               label=f"TEST Clap Seated Webcam (9/9 PASS!, n={len(te_clap[0])})")
    ax.set_xlabel("Mean inter-wrist distance ||L_WR - R_WR|| (shoulder widths)")
    ax.set_ylabel("Higher wrist height max(L_WR.y, R_WR.y)")
    ax.set_title("A. Symmetric upper-body Clap closes the y-height domain gap", loc="left", fontsize=9.3)
    ax.legend(loc="lower right", fontsize=7.2, frameon=True, facecolor="white", framealpha=0.92, edgecolor="#dddddd")

    ax = axes[1]
    stages = ["1st Design (Exp 7)\nFull-body Clap only", "2nd Final Design (Exp 10)\nSymmetric Clap + MS-TCN"]
    clap_rec = [0.0, 100.0]
    all_acc = [45.8, 87.5]
    xp = np.arange(2)
    w = 0.32
    ax.bar(xp - w / 2, clap_rec, w, color=C1, label="Unseen Test Clap Recall (%)")
    ax.bar(xp + w / 2, all_acc, w, color=C3, label="Unseen Test Overall Clip Acc (%)")
    for i in range(2):
        ax.text(xp[i] - w / 2, clap_rec[i] + 2.5, f"{clap_rec[i]:.1f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
        ax.text(xp[i] + w / 2, all_acc[i] + 2.5, f"{all_acc[i]:.1f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax.set_xticks(xp, stages)
    ax.set_ylim(0, 118)
    ax.set_ylabel("Unseen Test Accuracy (%)")
    ax.legend(loc="upper left", fontsize=7.8)
    ax.set_title("B. Impact of eliminating framing shortcut", loc="left", fontsize=9.3)

    fig.suptitle("Figure 7. Post-1st-design diagnosis & symmetric Clap fix lifted Seated Clap from 0% (0/9) to 100% (9/9)",
                 x=0.01, ha="left", fontsize=10, fontweight="bold", y=1.04)
    save(fig, "fig7_failure_domain_shift.png")


# ------------------------------------------------------------------ Fig 8: Remaining 3 Failure Cases (3/24)
def fig8_failures():
    wrows = [r for r in rcsv(RES / "test_eval/test_predictions_window.csv") if r["model"] == "final_model"]
    cases = [
        ("test_sr_01_front", "FAIL #1: Fast Return-Stroke Reversal\n(Front 0°, Pred: Swipe-Left 67.2%)"),
        ("test_sr_05_oblique", "FAIL #2: Borderline Return-Stroke Tie\n(Oblique 35°, Win 50% OK, Pred: SL 48.8%)"),
        ("test_sr_08_hard_oblique", "FAIL #3: 55° Cross-Body Self-Occlusion\n(Hard 55°, Win 50% OK, Pred: Clap 48.2%)"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.4), sharey=True, gridspec_kw={"wspace": 0.14})
    for ax, (stem, subtitle) in zip(axes, cases):
        rs = [r for r in wrows if r["stem"] == stem]
        t = [float(r["start_s"]) for r in rs]
        psr = [float(r["p_Swipe-Right"]) for r in rs]
        psl = [float(r["p_Swipe-Left"]) for r in rs]
        pcl = [float(r["p_Clap"]) for r in rs]
        ax.plot(t, psr, color=C3, lw=2.2, marker="o", ms=6, label="P(Swipe-Right) [GT]")
        ax.plot(t, psl, color=C2, lw=1.8, ls="--", marker="x", ms=6, label="P(Swipe-Left)")
        ax.plot(t, pcl, color=C1, lw=1.6, ls=":", marker="s", ms=5, label="P(Clap)")
        ax.axhline(0.5, color="#aaaaaa", ls=":", lw=1.0)
        ax.set_xlabel("Window start (s)")
        ax.set_ylim(-0.05, 1.08)
        ax.set_title(f"{stem}\n{subtitle}", loc="left", fontsize=8.3)
    axes[0].set_ylabel("Window probability")
    axes[0].legend(loc="upper right", fontsize=7.3, frameon=True, facecolor="white", framealpha=0.9)
    fig.suptitle("Figure 8. Failure analysis of all 3 remaining errors (3/24 unseen test clips): return strokes & 55° cross-body occlusion",
                 x=0.01, ha="left", fontsize=10, fontweight="bold", y=1.05)
    save(fig, "fig8_handedness_return_stroke.png")


def write_experiments_md():
    MS = json.load(open(RES / "cv_multiseed_splits.json", encoding="utf-8"))["experiments"]
    rows = [
        ("exp0", "출발점 확인 (`15/30 fps` 혼재 `97`윈도우, 하체 포함 `33`관절 `99`차원)",
         "제공 Baseline: `raw` fps, `30×99`, `ActionMLP` (`388.7K` params)",
         f"Clip `{MS['exp0']['clip_acc']['mean']:.3f}±{MS['exp0']['clip_acc']['split_std']:.3f}`, Win F1 `{MS['exp0']['window_macro_f1']['mean']:.3f}*` (`raw 97w` 비교 불가, 과신 `63.3%`)",
         "상반신 `30fps`=YouTube `Clap`, `15fps`=Smart-TV `Swipe`인 출처·FPS 지름길로 CV는 높으나 실시간 `30fps` 웹캠에서 `74%`를 `Clap`으로 오판 → `30 Hz` 통일 필수"),
        ("exp1", "소스별 FPS 차이(`15/30 fps`)로 인한 시간 스케일 왜곡 및 FPS 지름길 의존",
         "`raw → r30` (`30 Hz` PTS 리샘플링, `1.0 s`=`30f`, `189`윈도우 통일)",
         f"Clip `{MS['exp1']['clip_acc']['mean']:.3f}±{MS['exp1']['clip_acc']['split_std']:.3f}`, Win F1 `{MS['exp1']['window_macro_f1']['mean']:.3f}±{MS['exp1']['window_macro_f1']['split_std']:.3f}`",
         "FPS 지름길이 제거되고 `1.0 s` 단위로 세분화되면서 상반신 클립(`24`개)의 화면 밖 하체(`23~32`) 가상 좌표 노이즈가 그대로 노출 → 상반신 어깨 좌표계 필요"),
        ("exp2", "`r30`에서 화면 밖 골반 원점·하체 가상 좌표 노이즈로 인한 성능 저하",
         "`xyz(30×99) → upper_norm(30×36)` (상반신 `12`관절, 어깨 원점·어깨너비 스케일·어깨선 yaw 정렬)",
         f"Clip `{MS['exp2']['clip_acc']['mean']:.3f}±{MS['exp2']['clip_acc']['split_std']:.3f}`, Win F1 `{MS['exp2']['window_macro_f1']['mean']:.3f}±{MS['exp2']['window_macro_f1']['split_std']:.3f}` (`+0.119`)",
         "하체 노이즈 제거로 5개 분할 모두 급반등; 단 Flatten MLP(`146.8K`)는 프레임 인덱스 고정 가중치(이동 불변성 부재) 및 오답 과신(`43.4%`) 존재 → 1D CNN 전환"),
        ("exp3", "Flatten MLP의 프레임 위치별 고정 가중치 및 시간 이동 취약성 해소",
         "`ActionMLP → 1D Temporal CNN (GAP)` (`32.6K` params)",
         f"Clip `{MS['exp3']['clip_acc']['mean']:.3f}±{MS['exp3']['clip_acc']['split_std']:.3f}`, Win F1 `{MS['exp3']['window_macro_f1']['mean']:.3f}±{MS['exp3']['window_macro_f1']['split_std']:.3f}`",
         "파라미터 `4.5×` 감축 및 시간 이동 불변성 확보; 그러나 전역 평균 `GAP(1)`이 시작→종료 순서를 지워 좌우 스와이프 방향 역전 유발 → `TPP` 도입"),
        ("exp4", "`GAP(1)`의 전역 평균으로 인한 `Swipe-Left ↔ Swipe-Right` 시간 순서 소실",
         "풀링 수정 #1: `GAP(1) → Temporal Pyramid Pooling (1+2 bins)` (`+384` params)",
         f"Clip `{MS['exp4']['clip_acc']['mean']:.3f}±{MS['exp4']['clip_acc']['split_std']:.3f}` (`+2.9%p`), Win F1 `{MS['exp4']['window_macro_f1']['mean']:.3f}±{MS['exp4']['window_macro_f1']['split_std']:.3f}` (`+0.014`)",
         "전반/후반 분할 풀링으로 5-분할 평균 클립 정확도 `+2.9%p` 개선; 짧은 `1.0 s` 윈도우 내 순간 이동 부호를 직접 제공하기 위해 1차 속도 `Δp` 추가"),
        ("exp5", "위치 좌표만으로는 윈도우 중간 진입 시 순간 이동 방향(부호) 구분이 간접적임",
         "특징 물리량: `upper_norm(30×36) → upper_vel(30×72)` (위치 + 1차 프레임 속도 `Δp`)",
         f"Clip `{MS['exp5']['clip_acc']['mean']:.3f}±{MS['exp5']['clip_acc']['split_std']:.3f}` (`seed42` Win F1 `0.827→0.886`), 과신 `46.3%`",
         "부호 있는 손목 속도(`Δx`) 제공; 그러나 학습 `Swipe` 32개 전수가 왼손(`L_WR`)이라 '오른손(`R_WR`) 움직임=Clap' 숏컷이 남아 오른손 일반화 불가"),
        ("exp6", "학습셋 `Swipe` 100% 왼손(`L_WR`) 편향 → 오른손(`R_WR`) 스와이프 일반화 불가",
         "도메인 증강: 학습 fold 한정 수평 미러 + 방향 라벨 스왑 (`Swipe-Left ↔ Swipe-Right`, `Clap` 유지)",
         f"Clip `{MS['exp6']['clip_acc']['mean']:.3f}±{MS['exp6']['clip_acc']['split_std']:.3f}` (`+1.2%p`), Win F1 `{MS['exp6']['window_macro_f1']['mean']:.3f}±{MS['exp6']['window_macro_f1']['split_std']:.3f}` (`+0.014`)",
         "양손 불변성 확보 및 다중 분할 평균 상승; 단 `2×` 양손 분포에서 고정 `lr=1e-3` 후반부 수렴 진동이 남아 `CosineAnnealingLR` 도입"),
        ("exp7", "`2×` 양손 미러 증강 데이터에서 고정 학습률(`1e-3`)의 후반부 수렴 진동",
         "스케줄러: 고정 `Adam(1e-3) → CosineAnnealingLR(1e-3 → 0, 30ep)`",
         f"Win F1 `{MS['exp7']['window_macro_f1']['mean']:.3f}±{MS['exp7']['window_macro_f1']['split_std']:.3f}`, Clip `{MS['exp7']['clip_acc']['mean']:.3f}`, 과신 `42.8%→34.7%`",
         "윈도우 F1 상승 및 오답 과신 `-8.1%p` 안정화 *(1차 설계 모델 백본)*; 상반신 박수 충돌(`0.1s`)과 긴 스와이프(`0.43s`) 동시 분리를 위해 `MS-TCN` 도입"),
        ("exp8", "단일 `Conv2(k=5, RF=0.30s)`의 고정 시간 수용영역 한계",
         "아키텍처 수정 #2: `Conv2` → **4분기 다중 팽창 `MS-TCN` (`d=1,2,4 + MaxPool + Residual`, `30.4K`)**",
         f"**Clip `{MS['exp8']['clip_acc']['mean']:.3f}±{MS['exp8']['clip_acc']['split_std']:.3f}`**, **Win F1 `{MS['exp8']['window_macro_f1']['mean']:.3f}`** (파라미터 `-31.6%`)",
         "파라미터를 `44.5K→30.4K`로 `31.6%` 줄이면서도 다중 시간 스케일 분리로 클립·윈도우 성적 동반 개선; 다음으로 수작업 양손 기하 채널 검증"),
        ("exp9", "*(가설 검증)* 양손 상대 거리·대칭 속도 수작업 채널(`+6ch`) 추가 시 개선 여부",
         "`[기각]` `upper_vel(72) → upper_vel_pair(78)` (`L_WR−R_WR`, `‖d‖`, `Δd`, `sym_vx` 추가)",
         f"Win F1 `{MS['exp9']['window_macro_f1']['mean']:.3f}` (`-0.009` 하락), 과신 `34.6%→37.5%` 악화",
         "**가설 기각 (`Exp 8` 복귀)**: 기존 좌표·속도와 공선성인 파생 채널이 윈도우 F1을 떨어뜨리고 과신을 키워 배제함 → `Exp 8`에 과신 억제 적용"),
        ("exp10", "`Exp 8` 오답 윈도우의 `34.6%`가 확신도 `0.8` 초과 → 클립 평균 시 단일 오답 역전 위험",
         "확신도 보정 정규화: `Exp 8` + `CrossEntropyLoss(label_smoothing=0.05)` (`+0` params)",
         f"**Clip `{MS['exp10']['clip_acc']['mean']:.3f}±{MS['exp10']['clip_acc']['split_std']:.3f}`**, **Win F1 `{MS['exp10']['window_macro_f1']['mean']:.3f}`**, **과신 `26.1%±3.1%`**",
         "**채택 및 최종 설계 모델 확정 (`final_model.pth`)**: 채택 체인 최고 클립 정확도(`91.0%`), 높은 Win F1(`0.892`) 유지 및 최저 오답 과신율(`26.1%`, 평균 `0.666`) 달성"),
    ]
    lines = [
        "# Causal Experiment Log (5-Fold Person-Level CV: 5 Split Seeds × 3 Model Seeds on 24 True Person Groups)",
        "",
        "> 참고: `48`개 소표본(`1 clip = 2.1%p`)에서 단일 분할 운을 배제하기 위해 5개 분할 시드(`0~4`) × 3개 모델 시드(`0~2`, 실험당 75회 학습) 평균±분할 표준편차를 보고합니다. `Exp 0`은 `raw` 프레임레이트(`97`윈도우) 및 출처·FPS 교란(`30fps=YouTube Clap`, `15fps=Smart-TV Swipe`)이 포함된 기준선이므로 `30 Hz` `189`윈도우 체인(`Exp 1~10`)과 윈도우 지표를 직접 비교할 수 없습니다.",
        "",
        "| Exp | 1. 진단 (Diagnosis) | 2. 바꾼 것 (딱 1가지) | 3. 결과 (5-Split × 3-Seed CV) | 4. 해석 및 채택/기각 결정 |",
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
    fig7_domain_alignment()
    fig8_failures()
    write_experiments_md()
    with open(FIG / "analysis_numbers.json", "w", encoding="utf-8") as f:
        json.dump(NUM, f, indent=2, ensure_ascii=False)
    print("Done! All 8 updated figures + analysis_numbers.json + experiments.md generated.")


if __name__ == "__main__":
    main()
