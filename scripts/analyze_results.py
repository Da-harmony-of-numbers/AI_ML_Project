"""Figures and numbers for results/analysis.md (run after p3).

    python scripts/analyze_results.py

Reads results/exp*/ (metrics.json, predictions_clip.csv, predictions_window.csv), data/dataset/ and
data/processed/r30/, writes results/figures/fig*.png and results/figures/analysis_numbers.json.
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
from utils.pose_data import (L_AN, L_HIP, L_KN, L_SH, L_WR, R_AN, R_HIP, R_KN, R_SH, R_WR, _angle,
                             _canonicalize)

RES = ROOT / "results"
FIG = RES / "figures"
EXPS = ["exp0", "exp1", "exp2", "exp3"]
EXP_LABEL = {"exp0": "Exp 0\nbaseline", "exp1": "Exp 1\n30 Hz", "exp2": "Exp 2\nbody frame", "exp3": "Exp 3\ntemporal CNN"}
CLASSES = ["Hand-Wave", "Pick-Up", "Sit-to-Stand"]

# reference palette (light), validated: blue / orange / aqua
C1, C2, C3 = "#257de0", "#f47230", "#00b894"
CLASS_COLOR = dict(zip(CLASSES, (C1, C2, C3)))
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
BLUES = matplotlib.colors.LinearSegmentedColormap.from_list("seq", ["#f4f8fd", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])

plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": "#bdbdbd", "axes.labelcolor": INK2, "xtick.color": INK2,
    "ytick.color": INK2, "text.color": INK, "axes.titlecolor": INK, "axes.titlesize": 10,
    "axes.titleweight": "bold", "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "legend.frameon": False, "figure.dpi": 150, "savefig.dpi": 200, "savefig.bbox": "tight",
})

NUM = {}
LABEL_OFFSET = {("lean", "pickup_01"): (6, -16), ("lean", "pickup_12"): (8, 8), ("lean", "pickup_02"): (8, -14),
                ("lean", "pickup_03"): (-10, 8), ("wrist", "pickup_02"): "data:(96, 1.02)", ("wrist", "pickup_03"): (-10, 8),
                ("wrist", "pickup_01"): (8, 6), ("wrist", "pickup_12"): (8, 6)}


def rcsv(p):
    with open(p, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def metrics(e):
    return json.load(open(RES / e / "metrics.json", encoding="utf-8"))


def save(fig, name):
    fig.savefig(FIG / name)
    plt.close(fig)
    print("  wrote", name)


def annotate_cells(ax, M, fmt, thresh):
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            ax.text(j, i, fmt(i, j), ha="center", va="center", fontsize=8,
                    color="white" if M[i, j] > thresh else INK)


# ------------------------------------------------------------------ fig 1 dataset
def fig_dataset(videos):
    views = ["front_0", "oblique_30", "oblique_45", "side_90"]
    sources = ["YouTube", "UTD-MHAD", "Weizmann"]
    src = lambda s: "YouTube" if s.startswith("YouTube") else ("Weizmann" if s.startswith("Weizmann") else s)
    A = np.array([[sum(1 for v in videos if v["class"] == c and src(v["source"]) == s) for s in sources] for c in CLASSES])
    B = np.array([[sum(1 for v in videos if v["class"] == c and v["view"] == w) for w in views] for c in CLASSES])
    NUM["dataset_source"] = {c: dict(zip(sources, A[i].tolist())) for i, c in enumerate(CLASSES)}
    NUM["dataset_view"] = {c: dict(zip(views, B[i].tolist())) for i, c in enumerate(CLASSES)}
    fig, axes = plt.subplots(1, 2, figsize=(9, 2.8), gridspec_kw={"width_ratios": [3, 4]})
    for ax, M, cols, title in ((axes[0], A, sources, "Clips per class by source"),
                               (axes[1], B, ["front 0°", "oblique 30°", "oblique 45°", "side 90°"], "Clips per class by camera view")):
        ax.imshow(M, cmap=BLUES, vmin=0, vmax=12, aspect="auto")
        ax.set_xticks(range(len(cols)), cols)
        ax.set_yticks(range(3), CLASSES if ax is axes[0] else [])
        ax.grid(False)
        ax.tick_params(length=0)
        for s in ax.spines.values():
            s.set_visible(False)
        annotate_cells(ax, M, lambda i, j, M=M: str(M[i, j]), 6)
        ax.set_title(title, loc="left")
    fig.suptitle("Figure 1. Dataset: 36 clips, 12 per class — view and source differ by class", x=0.01, ha="left",
                 fontsize=10, fontweight="bold", y=1.04)
    save(fig, "fig1_dataset.png")


# ------------------------------------------------------------------ fig 2 progression
def fig_progression():
    M = {e: metrics(e) for e in EXPS}
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    x = np.arange(len(EXPS))
    rows = []
    for key, color, name, dy in (("clip_acc", C1, "Clip accuracy (36 clips)", 8),
                                 ("window_macro_f1", C2, "Window macro-F1", -14)):
        mean = np.array([M[e]["metrics"][key]["mean"] for e in EXPS])
        std = np.array([M[e]["metrics"][key]["std"] for e in EXPS])
        seeds = [[s[key] for s in M[e]["per_seed"]] for e in EXPS]
        for i, ss in enumerate(seeds):
            ax.scatter(np.full(len(ss), x[i] - 0.12), ss, s=14, color=color, alpha=0.45,
                       linewidths=0, zorder=2)
        ax.errorbar(x, mean, yerr=std, color=color, lw=2, marker="o", ms=7, capsize=3, zorder=3,
                    markeredgecolor="white", markeredgewidth=1.2, label=name)
        for i, m in enumerate(mean):
            above = key == "clip_acc"
            ax.text(x[i] + 0.04, m + std[i] + 0.008 if above else m - std[i] - 0.008, f"{m:.3f}", ha="left",
                    va="bottom" if above else "top", fontsize=8, color=INK)
        rows.append((key, mean, std))
    ax.set_xticks(x, [EXP_LABEL[e] for e in EXPS])
    ax.set_ylim(0.5, 1.0)
    ax.set_ylabel("score (5-fold CV, mean ± std over 3 seeds)")
    ax.legend(loc="lower right")
    ax.set_title("Figure 2. Each change vs. the provided baseline (faint dots left of each point = the 3 seeds)", loc="left")
    save(fig, "fig2_progression.png")
    NUM["progression"] = {e: {k: round(M[e]["metrics"][k]["mean"], 3) for k in ("clip_acc", "window_macro_f1", "window_acc", "train_acc")}
                          | {"gap": round(M[e]["metrics"]["gap_train_minus_val"], 3),
                             "window_f1_seeds": [round(s["window_macro_f1"], 3) for s in M[e]["per_seed"]],
                             "clip_acc_seeds": [round(s["clip_acc"], 3) for s in M[e]["per_seed"]]} for e in EXPS}


# ------------------------------------------------------------------ fig 3 overfitting
def fig_overfit():
    M = {e: metrics(e) for e in EXPS}
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4), gridspec_kw={"width_ratios": [1, 1.3]})
    ax = axes[0]
    x = np.arange(len(EXPS))
    tr = [M[e]["metrics"]["train_acc"]["mean"] for e in EXPS]
    va = [M[e]["metrics"]["window_acc"]["mean"] for e in EXPS]
    for i in x:
        ax.plot([i, i], [va[i], tr[i]], color="#bdbdbd", lw=2, zorder=1)
        ax.annotate(f"gap {tr[i] - va[i]:.2f}", (i, (tr[i] + va[i]) / 2), textcoords="offset points", xytext=(-6, 0),
                    fontsize=8, color=INK2, va="center", ha="right")
    ax.scatter(x, tr, color=C1, s=45, zorder=3, edgecolor="white", label="train accuracy")
    ax.scatter(x, va, color=C2, s=45, zorder=3, edgecolor="white", label="validation accuracy (window)")
    ax.set_xticks(x, ["Exp 0", "Exp 1", "Exp 2", "Exp 3"])
    ax.set_ylim(0.5, 1.03)
    ax.set_xlim(-0.75, 3.3)
    ax.legend(loc="lower right")
    ax.set_title("Train vs. validation (last epoch)", loc="left")

    ax = axes[1]
    for e, color, name in (("exp0", C1, "Exp 0 ActionMLP"), ("exp3", C2, "Exp 3 temporal CNN")):
        ep, trc, vac = learning_curves(e)
        ax.plot(ep, trc, color=color, lw=1.2, alpha=0.45)
        ax.plot(ep, vac, color=color, lw=2, label=f"{name}: validation")
    ax.set_xlabel("epoch")
    ax.set_ylabel("window accuracy")
    ax.set_ylim(0.25, 1.03)
    ax.legend(loc="lower right")
    ax.set_title("Learning curves (mean over 5 folds × 3 seeds; thin = train)", loc="left")
    fig.suptitle("Figure 3. Overfitting shrinks: train−validation gap 0.43 → 0.19", x=0.01, ha="left",
                 fontsize=10, fontweight="bold", y=1.03)
    save(fig, "fig3_overfitting.png")


def learning_curves(e):
    """Re-run nothing: rebuild mean curves from the stored learning_curve data if present, else from metrics."""
    p = RES / e / "curves.json"
    d = json.load(open(p, encoding="utf-8"))
    return np.arange(1, len(d["train_acc"]) + 1), np.array(d["train_acc"]), np.array(d["val_acc"])


# ------------------------------------------------------------------ fig 4 per-class F1
def fig_per_class():
    M = {e: metrics(e) for e in EXPS}
    fig, ax = plt.subplots(figsize=(7, 3.4))
    x = np.arange(len(EXPS))
    for c in CLASSES:
        v = [M[e]["metrics"]["per_class_f1"][c] for e in EXPS]
        ax.plot(x, v, color=CLASS_COLOR[c], lw=2, marker="o", ms=7, markeredgecolor="white", markeredgewidth=1.2, label=c)
        ax.annotate(f"{c} {v[-1]:.2f}", (x[-1], v[-1]), textcoords="offset points", xytext=(10, 0), va="center",
                    fontsize=8, color=INK)
        ax.annotate(f"{v[0]:.2f}", (x[0], v[0]), textcoords="offset points", xytext=(-10, 0), ha="right", va="center",
                    fontsize=8, color=INK2)
    ax.set_xticks(x, [EXP_LABEL[e] for e in EXPS])
    ax.set_xlim(-0.5, 3.9)
    ax.set_ylim(0.2, 1.0)
    ax.set_ylabel("window F1 (mean over 3 seeds)")
    ax.legend(loc="lower right", ncol=3)
    ax.set_title("Figure 4. Per-class F1: Pick-Up and Sit-to-Stand gain most, Hand-Wave stays high", loc="left")
    save(fig, "fig4_per_class_f1.png")
    NUM["per_class_f1"] = {e: M[e]["metrics"]["per_class_f1"] for e in EXPS}


# ------------------------------------------------------------------ fig 5 confusion
def fig_confusion():
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
    for ax, e, title in ((axes[0], "exp0", "Exp 0 baseline (172 windows)"), (axes[1], "exp3", "Exp 3 final (229 windows)")):
        cm = np.array(metrics(e)["diagnostics"]["confusion_window"])
        pct = cm / cm.sum(1, keepdims=True)
        ax.imshow(pct, cmap=BLUES, vmin=0, vmax=1)
        annotate_cells(ax, pct, lambda i, j, cm=cm, pct=pct: f"{pct[i, j]:.0%}\n({cm[i, j]})", 0.55)
        ax.set_xticks(range(3), CLASSES)
        ax.set_yticks(range(3), CLASSES)
        ax.set_xlabel("predicted")
        ax.set_ylabel("true")
        ax.grid(False)
        ax.tick_params(length=0)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_title(title, loc="left")
        NUM.setdefault("confusion_window", {})[e] = cm.tolist()
    fig.suptitle("Figure 5. Window-level confusion (row %, out-of-fold, seed-averaged): Pick-Up → Sit-to-Stand remains the main error",
                 x=0.01, ha="left", fontsize=10, fontweight="bold", y=1.02)
    save(fig, "fig5_confusion.png")


# ------------------------------------------------------------------ fig 6 frame rate (exp0 -> exp1)
def fig_framerate():
    groups = [("15 fps\nUTD", lambda f: f < 20), ("25 fps\nWeizmann + 1 YT", lambda f: 20 <= f < 27),
              ("30 fps\nYouTube", lambda f: 27 <= f < 40), ("60 fps\nYouTube", lambda f: f >= 40)]
    fps_of = {v["stem"]: float(v["fps"]) for v in rcsv(ROOT / "data/dataset/videos.csv")}
    out = {}
    for e in ("exp0", "exp1"):
        W = rcsv(RES / e / "predictions_window.csv")
        out[e] = []
        for name, fn in groups:
            sel = [int(r["correct"]) for r in W if fn(fps_of[r["stem"]])]
            out[e].append((np.mean(sel), len(sel)))
    fig, ax = plt.subplots(figsize=(7.5, 3.4))
    x = np.arange(len(groups))
    w = 0.36
    for k, (e, color, name) in enumerate((("exp0", C1, "Exp 0 (30 frames = 2.0 / 1.2 / 1.0 / 0.5 s)"),
                                         ("exp1", C2, "Exp 1 (every window = 1.0 s)"))):
        vals = [a for a, _ in out[e]]
        xs = x + (k - 0.5) * (w + 0.02)
        ax.bar(xs, vals, width=w, color=color, label=name)
        for xi, (a, n) in zip(xs, out[e]):
            ax.text(xi, a + 0.02, f"{a:.0%}\nn={n}", ha="center", va="bottom", fontsize=7.5, color=INK)
    ax.set_xticks(x, [g for g, _ in groups])
    ax.set_ylim(0, 1.15)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_ylabel("window accuracy")
    ax.legend(loc="upper left", ncol=2)
    ax.set_title("Figure 6. Exp 0 errors sit in the 30 fps YouTube clips — resampling to 30 Hz (Exp 1) does not fix them",
                 loc="left")
    save(fig, "fig6_framerate.png")
    NUM["window_acc_by_fps"] = {e: {g.split("\n")[0]: {"acc": round(a, 3), "n": n} for (g, _), (a, n) in zip(groups, out[e])}
                                for e in out}


# ------------------------------------------------------------------ fig 7 view (exp1 -> exp2)
def fig_view(videos):
    d = np.load(ROOT / "data/dataset/windows_r30.npz")
    W, vid = d["W"].astype(float), d["video"]
    C = _canonicalize(W)
    cats, xs_, zs_ = [], [], []
    for view, vname in (("side_90", "side view"), ("front_0", "front view")):
        ids = [int(v["id"]) for v in videos if v["view"] == view and v["class"] != "Hand-Wave"]
        m = np.isin(vid, ids)
        for S, frame in ((W, "camera coords"), (C, "body coords")):
            tr = S[m][:, :, [L_SH, R_SH]].mean(2) - S[m][:, :, [L_HIP, R_HIP]].mean(2)
            t = tr.reshape(-1, 3)
            t = t / np.linalg.norm(t, axis=1, keepdims=True)
            lean = t[:, 1] < np.cos(np.radians(30))
            cats.append(f"{vname}\n{frame}")
            xs_.append(abs(t[lean, 0]).mean())
            zs_.append(abs(t[lean, 2]).mean())
    NUM["lean_axis"] = {c.replace("\n", ", "): {"x": round(a, 2), "z": round(b, 2)} for c, a, b in zip(cats, xs_, zs_)}

    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), gridspec_kw={"width_ratios": [1.1, 1]})
    ax = axes[0]
    x = np.arange(len(cats))
    w = 0.36
    for k, (vals, color, name) in enumerate(((xs_, C1, "|x| (camera left-right)"), (zs_, C2, "|z| (camera depth)"))):
        xx = x + (k - 0.5) * (w + 0.02)
        ax.bar(xx, vals, width=w, color=color, label=name)
        for xi, v in zip(xx, vals):
            ax.text(xi, v + 0.02, f"{v:.2f}", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(x, cats)
    ax.set_ylim(0, 1)
    ax.set_ylabel("mean |component| of trunk direction")
    ax.legend(loc="upper right", ncol=1)
    ax.set_title("Forward lean (>30°): axis depends on camera view\nuntil coordinates are body-aligned", loc="left")

    ax = axes[1]
    groups = [("front_0", "front 0°", C1), ("side_90", "side 90°", C2), ("oblique", "oblique 30/45°", C3)]
    for key, name, color in groups:
        ids = [v["stem"] for v in videos if v["class"] != "Hand-Wave" and (v["view"] == key or (key == "oblique" and v["view"].startswith("oblique")))]
        accs = []
        for e in EXPS:
            P = {r["stem"]: int(r["correct"]) for r in rcsv(RES / e / "predictions_clip.csv")}
            accs.append(np.mean([P[s] for s in ids]))
        ax.plot(range(4), accs, color=color, lw=2, marker="o", ms=7, markeredgecolor="white", markeredgewidth=1.2,
                label=f"{name} (n={len(ids)})")
        ax.annotate(f"{accs[-1]:.0%}", (3, accs[-1]), textcoords="offset points", xytext=(8, 0), va="center", fontsize=8)
        NUM.setdefault("clip_acc_by_view_pickup_sts", {})[name] = {"n": len(ids), **{e: round(a, 3) for e, a in zip(EXPS, accs)}}
    ax.set_xticks(range(4), [EXP_LABEL[e] for e in EXPS])
    ax.set_ylim(-0.05, 1.08)
    ax.set_xlim(-0.3, 3.4)
    ax.set_ylabel("clip accuracy (Pick-Up + Sit-to-Stand)")
    ax.legend(loc="lower right")
    ax.set_title("Clip accuracy by view, Pick-Up and Sit-to-Stand clips", loc="left")
    fig.suptitle("Figure 7. Exp 1 → Exp 2 diagnosis: camera-relative coordinates let the view act as a class cue",
                 x=0.01, ha="left", fontsize=10, fontweight="bold", y=1.04)
    save(fig, "fig7_view.png")


# ------------------------------------------------------------------ fig 8 per-clip map
def fig_clip_map(videos):
    stems = [v["stem"] for v in videos]
    A = np.zeros((len(stems), len(EXPS)))
    wrong = np.zeros_like(A, dtype=bool)
    for j, e in enumerate(EXPS):
        P = {r["stem"]: r for r in rcsv(RES / e / "predictions_clip.csv")}
        for i, s in enumerate(stems):
            A[i, j] = float(P[s]["window_acc"])
            wrong[i, j] = P[s]["correct"] == "0"
    fig, ax = plt.subplots(figsize=(6.2, 10.5))
    ax.imshow(A, cmap=BLUES, vmin=0, vmax=1, aspect="auto")
    for i in range(len(stems)):
        for j in range(len(EXPS)):
            txt = f"{A[i, j]:.2f}" + ("  ✗" if wrong[i, j] else "")
            ax.text(j, i, txt, ha="center", va="center", fontsize=6.8, color="white" if A[i, j] > 0.55 else INK)
    ylab = [f"{v['stem'].rsplit('_', 1)[0] if '_yt_' not in v['stem'] else v['stem'][:v['stem'].index('_yt_') + 3]}"
            f"  ·  {v['view'].replace('_', ' ')}°" for v in videos]
    ax.set_yticks(range(len(stems)), ylab, fontsize=7)
    ax.set_xticks(range(len(EXPS)), [EXP_LABEL[e].replace("\n", " ") for e in EXPS], fontsize=7.5)
    ax.xaxis.tick_top()
    ax.grid(False)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    for b in (11.5, 23.5):
        ax.axhline(b, color="white", lw=3)
    ax.set_title("Figure 8. Per-clip window accuracy (cell) and wrong clip-level prediction (✗)\n"
                 "rows: Hand-Wave 1–12, Pick-Up 13–24, Sit-to-Stand 25–36", loc="left", fontsize=9, pad=28)
    save(fig, "fig8_clip_map.png")
    NUM["wrong_clips"] = {e: [s for i, s in enumerate(stems) if wrong[i, j]] for j, e in enumerate(EXPS)}


# ------------------------------------------------------------------ fig 9 failure analysis
def fig_failures(videos):
    pred3 = {r["stem"]: r for r in rcsv(RES / "exp3" / "predictions_clip.csv")}
    pts = []
    for v in videos:
        if v["class"] == "Hand-Wave":
            continue
        s = np.load(ROOT / f"data/processed/r30/{v['class']}/{v['stem']}.npy").astype(float)
        knee = np.degrees(np.minimum(_angle(s[:, L_HIP], s[:, L_KN], s[:, L_AN]), _angle(s[:, R_HIP], s[:, R_KN], s[:, R_AN])))
        tr = (s[:, L_SH] + s[:, R_SH]) / 2 - (s[:, L_HIP] + s[:, R_HIP]) / 2
        lean = np.degrees(np.arccos(np.clip(tr[:, 1] / np.linalg.norm(tr, axis=1), -1, 1)))
        torso = np.linalg.norm(tr, axis=1).mean()
        foot = np.minimum(s[:, L_AN, 1], s[:, R_AN, 1])
        wr = np.minimum(s[:, L_WR, 1], s[:, R_WR, 1])
        pts.append(dict(stem=v["stem"], cls=v["class"], knee=knee.min(), lean=lean.max(),
                        wrist=((wr - foot) / torso).min(), wrong=pred3[v["stem"]]["correct"] == "0"))
    NUM["kinematics"] = [{k: (round(float(val), 2) if isinstance(val, (float, np.floating)) else val) for k, val in p.items()} for p in pts]

    W3 = rcsv(RES / "exp3" / "predictions_window.csv")
    conf_ok = [max(float(r[f"p_{c}"]) for c in CLASSES) for r in W3 if r["correct"] == "1"]
    conf_bad = [max(float(r[f"p_{c}"]) for c in CLASSES) for r in W3 if r["correct"] == "0"]
    NUM["confidence_exp3"] = {"correct_mean": round(float(np.mean(conf_ok)), 3), "wrong_mean": round(float(np.mean(conf_bad)), 3),
                              "n_correct": len(conf_ok), "n_wrong": len(conf_bad),
                              "wrong_above_0.8": round(float(np.mean(np.array(conf_bad) > 0.8)), 3),
                              "correct_above_0.8": round(float(np.mean(np.array(conf_ok) > 0.8)), 3)}

    fig = plt.figure(figsize=(12, 7.2))
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 0.9], hspace=0.45, wspace=0.25)
    for k, (ykey, ylab) in enumerate((("lean", "max trunk lean (°)"), ("wrist", "lowest wrist height above feet (torso lengths)"))):
        ax = fig.add_subplot(gs[0, k])
        for c in ("Pick-Up", "Sit-to-Stand"):
            P = [p for p in pts if p["cls"] == c]
            ax.scatter([p["knee"] for p in P], [p[ykey] for p in P], s=42, color=CLASS_COLOR[c], edgecolor="white",
                       linewidths=1.2, label=c, zorder=3)
        for p in pts:
            if p["wrong"]:
                ax.scatter(p["knee"], p[ykey], s=150, facecolor="none", edgecolor=INK, linewidths=1.2, zorder=4)
                off = LABEL_OFFSET.get((ykey, p["stem"][:9]), (8, 6))
                label = p["stem"].split("_")[0] + "_" + p["stem"].split("_")[1] + " ✗"
                if isinstance(off, str):          # fixed position in data coordinates, joined by a thin leader line
                    ax.annotate(label, (p["knee"], p[ykey]), xytext=eval(off[5:]), textcoords="data", fontsize=7.5,
                                color=INK, arrowprops=dict(arrowstyle="-", color="#9c9c9c", lw=0.8, shrinkB=7))
                else:
                    ax.annotate(label, (p["knee"], p[ykey]), textcoords="offset points", xytext=off, fontsize=7.5,
                                color=INK, ha="right" if off[0] < 0 else "left")
        ax.set_xlabel("smallest knee angle in clip (°)  ← deeper bend")
        ax.set_ylabel(ylab)
        if k == 0:
            ax.legend(loc="upper right")
        ax.set_title(["Squat-style Pick-Up clips sit among Sit-to-Stand", "pickup_02 / pickup_03 never bring the hands low"][k],
                     loc="left")

    ax = fig.add_subplot(gs[1, 0])
    for stem, color in (("pickup_01_yt_N2fS83qF4lA", C1), ("pickup_02_yt_4rc1aya3yW0", C2), ("pickup_03_yt_gkMW-hLJzhA", C3)):
        R = [r for r in W3 if r["stem"] == stem]
        t = [float(r["start_s"]) + 0.5 for r in R]
        p = [float(r["p_Pick-Up"]) for r in R]
        ax.plot(t, p, color=color, lw=2, marker="o", ms=4, label=stem.rsplit("_", 1)[0])
    ax.axhline(1 / 3, color="#bdbdbd", lw=1)
    ax.text(0.02, 1 / 3 + 0.02, "chance", transform=ax.get_yaxis_transform(), fontsize=7, color=INK2)
    ax.set_ylim(-0.03, 1.03)
    ax.set_xlabel("window centre (s)")
    ax.set_ylabel("P(Pick-Up), Exp 3")
    ax.legend(loc="upper right")
    ax.set_title("Failing YouTube Pick-Up clips over time (true class = Pick-Up)", loc="left")

    ax = fig.add_subplot(gs[1, 1])
    bins = np.linspace(1 / 3, 1, 11)
    ax.hist([conf_ok, conf_bad], bins=bins, color=[C1, C2], label=[f"correct windows (n={len(conf_ok)})", f"wrong windows (n={len(conf_bad)})"],
            rwidth=0.85)
    ax.set_xlabel("confidence = max class probability (Exp 3, out-of-fold)")
    ax.set_ylabel("windows")
    ax.legend(loc="upper left")
    ax.set_title("Many wrong windows are still confident", loc="left")
    fig.suptitle("Figure 9. Failure analysis of the final model", x=0.01, ha="left", fontsize=10, fontweight="bold", y=0.98)
    save(fig, "fig9_failures.png")

    # transitions
    tr = {}
    for a, b in zip(EXPS, EXPS[1:]):
        A = {r["stem"]: r["correct"] for r in rcsv(RES / a / "predictions_clip.csv")}
        B = {r["stem"]: r["correct"] for r in rcsv(RES / b / "predictions_clip.csv")}
        tr[f"{a}->{b}"] = {"fixed": [s for s in A if A[s] == "0" and B[s] == "1"],
                           "broken": [s for s in A if A[s] == "1" and B[s] == "0"]}
    NUM["clip_transitions"] = tr


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    videos = rcsv(ROOT / "data/dataset/videos.csv")
    fig_dataset(videos)
    fig_progression()
    fig_overfit()
    fig_per_class()
    fig_confusion()
    fig_framerate()
    fig_view(videos)
    fig_clip_map(videos)
    fig_failures(videos)
    with open(FIG / "analysis_numbers.json", "w", encoding="utf-8") as f:
        json.dump(NUM, f, indent=1, ensure_ascii=False)
    print("  wrote analysis_numbers.json")


if __name__ == "__main__":
    main()
