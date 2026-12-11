"""Step 3. Experiments: provided baseline ActionMLP vs. later changes, one change per experiment.

    python scripts/p3_train_mlp.py --exp exp0          # one experiment
    python scripts/p3_train_mlp.py --exp all           # every experiment in EXPERIMENTS

Evaluation (identical for every experiment):
  5-fold person-level cross-validation (folds from p2) x 3 seeds; training hyper-parameters of the provided
  baseline (Adam 1e-3, batch 16, 30 epochs). Metrics are taken at the last epoch (no checkpoint picked on the
  validation fold). Window-level = one prediction per 30-frame window; clip-level = window probabilities
  averaged per clip (as p4 does).

Outputs:
  results/<exp>/metrics.json, predictions_clip.csv, confusion_matrix_window.png, confusion_matrix_clip.png,
  learning_curve.png;  results/summary.md;  checkpoints/<exp>.pth (trained on all 36 clips)
"""
import argparse
import csv
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from utils.pose_data import DATASET_DIR, make_features, mirror_labels

RESULTS_DIR = ROOT / "results"
MODEL_DIR = ROOT / "checkpoints"

BATCH_SIZE = 16
EPOCHS = 30
LEARNING_RATE = 0.001
SEEDS = (0, 1, 2)
FINAL_EXPERIMENT = "exp10"   # frozen on 5-fold CV (MS-TCN + TPP + Vel + MirrorSwap + CosineLR + LS=0.05)

# One entry per experiment. Each one changes exactly one thing relative to the experiment it builds on.
EXPERIMENTS = {
    "exp0": dict(base=None, variant="raw", feature="xyz", model="mlp", flip=False,
                 change="Provided baseline: raw keypoints (source frame rate), 30x99 input, ActionMLP"),
    "exp1": dict(base="exp0", variant="r30", feature="xyz", model="mlp", flip=False,
                 change="Resample every clip to 30 Hz on PTS so every 30-frame window spans 1.0 s"),
    "exp2": dict(base="exp1", variant="r30", feature="upper_norm", model="mlp", flip=False,
                 change="Upper-body shoulder-frame coordinates (12 joints 11..22, shoulder-centred/scaled/yaw-aligned, 30x36)"),
    "exp3": dict(base="exp2", variant="r30", feature="upper_norm", model="cnn", flip=False,
                 change="Model: ActionMLP (flatten) -> 1D Temporal CNN with global average pooling (GAP)"),
    "exp4": dict(base="exp3", variant="r30", feature="upper_norm", model="cnn_tpp", flip=False,
                 change="Architecture fix: GAP -> Temporal Pyramid Pooling (1+2 bins) to preserve start->end order"),
    "exp5": dict(base="exp4", variant="r30", feature="upper_vel", model="cnn_tpp", flip=False,
                 change="Feature physics: add 1st-order joint velocity Δp (30x36 -> 30x72) for signed swipe direction"),
    "exp6": dict(base="exp5", variant="r30", feature="upper_vel", model="cnn_tpp", flip="swap",
                 change="Augmentation: horizontal mirror + directional label swap (Swipe-Left <-> Swipe-Right) on train folds"),
    "exp7": dict(base="exp6", variant="r30", feature="upper_vel", model="cnn_tpp", flip="swap", scheduler="cosine",
                 change="Hyperparameter: fixed Adam LR -> CosineAnnealingLR (1e-3 -> 0 over 30 epochs)"),
    "exp8": dict(base="exp7", variant="r30", feature="upper_vel", model="ms_tcn_tpp", flip="swap", scheduler="cosine",
                 change="Backbone: Conv2(k=5) -> 4-branch Multi-Scale Dilated TCN (d=1,2,4 + MaxPool + Residual)"),
    "exp9": dict(base="exp8", variant="r30", feature="upper_vel_pair", model="ms_tcn_tpp", flip="swap", scheduler="cosine",
                 change="[Rejected] Bimanual geometry: add 6 hand-crafted wrist channels (30x78 -> higher seed std)"),
    "exp10": dict(base="exp8", variant="r30", feature="upper_vel", model="ms_tcn_tpp", flip="swap", scheduler="cosine",
                  label_smoothing=0.05,
                  change="Calibration: CrossEntropy label_smoothing=0.05 on Exp 8 MS-TCN to curb wrong-window overconfidence"),
    "exp11": dict(base="exp10", variant="r30", feature="upper_vel", model="ms_tcn_tpp", flip="swap", scheduler="cosine",
                  label_smoothing=0.05, conv_dropout=0.15,
                  change="[Rejected] Channel regularization: Dropout1d(0.15) underfits 30K MS-TCN (Clip Acc 0.958->0.910)"),
}


# TODO (Optional):
# Design a domain-specific model for your motion classification task.
class ActionMLP(nn.Module):
    """Provided baseline (unchanged except num_classes)."""

    def __init__(self, input_size=30 * 99, num_classes=2):
        super().__init__()

        self.network = nn.Sequential(
            nn.Flatten(),
            nn.Linear(input_size, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, num_classes)
        )

    def forward(self, x):
        return self.network(x)


class TemporalCNN(nn.Module):
    """1D convolution over time: the same filters slide along the 30 frames."""

    def __init__(self, in_channels, num_classes, hidden=64, kernel=5, dropout=0.3):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(in_channels, hidden, kernel, padding=kernel // 2),
            nn.BatchNorm1d(hidden),
            nn.ReLU(),
            nn.Conv1d(hidden, hidden, kernel, padding=kernel // 2),
            nn.BatchNorm1d(hidden),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
        )
        self.head = nn.Sequential(nn.Flatten(), nn.Dropout(dropout), nn.Linear(hidden, num_classes))

    def forward(self, x):                      # x: (N, L, D)
        return self.head(self.features(x.transpose(1, 2)))


class TemporalPyramidCNN(nn.Module):
    """1D Temporal CNN with Temporal Pyramid Pooling (1 + 2 bins) to preserve start->end directional order."""

    def __init__(self, in_channels, num_classes, hidden=64, kernel=5, dropout=0.3, conv_dropout=0.0):
        super().__init__()
        layers = [
            nn.Conv1d(in_channels, hidden, kernel, padding=kernel // 2),
            nn.BatchNorm1d(hidden),
            nn.ReLU(),
        ]
        if conv_dropout > 0:
            layers.append(nn.Dropout1d(conv_dropout))
        layers += [
            nn.Conv1d(hidden, hidden, kernel, padding=kernel // 2),
            nn.BatchNorm1d(hidden),
            nn.ReLU(),
        ]
        if conv_dropout > 0:
            layers.append(nn.Dropout1d(conv_dropout))
        self.conv = nn.Sequential(*layers)
        self.pool1 = nn.AdaptiveAvgPool1d(1)
        self.pool2 = nn.AdaptiveAvgPool1d(2)
        self.head = nn.Sequential(nn.Flatten(), nn.Dropout(dropout), nn.Linear(hidden * 3, num_classes))

    def forward(self, x):                      # x: (N, L, D)
        h = self.conv(x.transpose(1, 2))
        p1 = self.pool1(h).flatten(1)
        p2 = self.pool2(h).flatten(1)
        return self.head(torch.cat([p1, p2], dim=1))


class MultiScaleBlock1D(nn.Module):
    """4-branch Multi-Scale Dilated TCN block (MS-G3D / CTR-GCN style):
    1x1 bottleneck (C -> C/4) per branch + [d=1, d=2, d=4 (k=3), MaxPool(k=3)] -> Concat + BN + Residual + ReLU."""

    def __init__(self, channels=64, conv_dropout=0.0):
        super().__init__()
        assert channels % 4 == 0
        mid = channels // 4
        self.b1 = nn.Sequential(
            nn.Conv1d(channels, mid, 1, bias=False),
            nn.BatchNorm1d(mid),
            nn.ReLU(),
            nn.Conv1d(mid, mid, 3, padding=1, dilation=1, bias=False),
        )
        self.b2 = nn.Sequential(
            nn.Conv1d(channels, mid, 1, bias=False),
            nn.BatchNorm1d(mid),
            nn.ReLU(),
            nn.Conv1d(mid, mid, 3, padding=2, dilation=2, bias=False),
        )
        self.b3 = nn.Sequential(
            nn.Conv1d(channels, mid, 1, bias=False),
            nn.BatchNorm1d(mid),
            nn.ReLU(),
            nn.Conv1d(mid, mid, 3, padding=4, dilation=4, bias=False),
        )
        self.b4 = nn.Sequential(
            nn.MaxPool1d(kernel_size=3, stride=1, padding=1),
            nn.Conv1d(channels, mid, 1, bias=False),
        )
        self.bn = nn.BatchNorm1d(channels)
        self.act = nn.ReLU()
        self.drop = nn.Dropout1d(conv_dropout) if conv_dropout > 0 else nn.Identity()

    def forward(self, x):
        out = torch.cat([self.b1(x), self.b2(x), self.b3(x), self.b4(x)], dim=1)
        out = self.act(self.bn(out) + x)
        return self.drop(out)


class MSTemporalPyramidCNN(nn.Module):
    """1D Stem Conv + Multi-Scale Dilated TCN Block + Temporal Pyramid Pooling (1+2 bins)."""

    def __init__(self, in_channels, num_classes, hidden=64, kernel=5, dropout=0.3, conv_dropout=0.0):
        super().__init__()
        stem = [
            nn.Conv1d(in_channels, hidden, kernel, padding=kernel // 2),
            nn.BatchNorm1d(hidden),
            nn.ReLU(),
        ]
        if conv_dropout > 0:
            stem.append(nn.Dropout1d(conv_dropout))
        self.stem = nn.Sequential(*stem)
        self.ms_block = MultiScaleBlock1D(hidden, conv_dropout=conv_dropout)
        self.pool1 = nn.AdaptiveAvgPool1d(1)
        self.pool2 = nn.AdaptiveAvgPool1d(2)
        self.head = nn.Sequential(nn.Flatten(), nn.Dropout(dropout), nn.Linear(hidden * 3, num_classes))

    def forward(self, x):
        h = self.ms_block(self.stem(x.transpose(1, 2)))
        p1 = self.pool1(h).flatten(1)
        p2 = self.pool2(h).flatten(1)
        return self.head(torch.cat([p1, p2], dim=1))


def build_model(cfg, seq_len, n_feat, num_classes):
    m = cfg["model"]
    if m == "mlp":
        return ActionMLP(input_size=seq_len * n_feat, num_classes=num_classes)
    if m == "cnn":
        return TemporalCNN(n_feat, num_classes,
                           hidden=cfg.get("hidden", 64),
                           kernel=cfg.get("kernel", 5),
                           dropout=cfg.get("dropout", 0.3))
    if m == "cnn_tpp":
        return TemporalPyramidCNN(n_feat, num_classes,
                                  hidden=cfg.get("hidden", 64),
                                  kernel=cfg.get("kernel", 5),
                                  dropout=cfg.get("dropout", 0.3),
                                  conv_dropout=cfg.get("conv_dropout", 0.0))
    if m == "ms_tcn_tpp":
        return MSTemporalPyramidCNN(n_feat, num_classes,
                                    hidden=cfg.get("hidden", 64),
                                    kernel=cfg.get("kernel", 5),
                                    dropout=cfg.get("dropout", 0.3),
                                    conv_dropout=cfg.get("conv_dropout", 0.0))
    raise ValueError(m)


# ---------------------------------------------------------------- training
def train_one(cfg, X_tr, y_tr, X_va, y_va, seed, num_classes):
    torch.manual_seed(seed)
    np.random.seed(seed)
    epochs = cfg.get("epochs", EPOCHS)
    lr = cfg.get("lr", LEARNING_RATE)
    wd = cfg.get("weight_decay", 0.0)
    ls = cfg.get("label_smoothing", 0.0)
    model = build_model(cfg, X_tr.shape[1], X_tr.shape[2], num_classes)
    criterion = nn.CrossEntropyLoss(label_smoothing=ls)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    scheduler = (torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
                 if cfg.get("scheduler") == "cosine" else None)
    gen = torch.Generator().manual_seed(seed)
    loader = DataLoader(TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(y_tr)),
                        batch_size=cfg.get("batch_size", BATCH_SIZE), shuffle=True, generator=gen)
    Xv, yv = torch.from_numpy(X_va), torch.from_numpy(y_va)
    hist = {k: [] for k in ("train_loss", "train_acc", "val_loss", "val_acc")}
    for _ in range(epochs):
        model.train()
        tl, tc = 0.0, 0
        for X, y in loader:
            optimizer.zero_grad()
            logits = model(X)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            tl += loss.item() * len(y)
            tc += (logits.argmax(1) == y).sum().item()
        if scheduler is not None:
            scheduler.step()
        hist["train_loss"].append(tl / len(y_tr))
        hist["train_acc"].append(tc / len(y_tr))
        if len(y_va):
            model.eval()
            with torch.no_grad():
                lv = model(Xv)
                hist["val_loss"].append(criterion(lv, yv).item())
                hist["val_acc"].append((lv.argmax(1) == yv).float().mean().item())
    model.eval()
    with torch.no_grad():
        probs = torch.softmax(model(Xv), 1).numpy() if len(y_va) else None
    return model, hist, probs


def load_experiment_data(cfg):
    d = np.load(DATASET_DIR / f"windows_{cfg['variant']}.npz")
    X = make_features(cfg["feature"], d["W"])
    X_flip = make_features(cfg["feature"], d["W_flip"]) if cfg["flip"] else None
    with open(DATASET_DIR / "videos.csv", encoding="utf-8") as f:
        videos = list(csv.DictReader(f))
    with open(DATASET_DIR / "labels.json", encoding="utf-8") as f:
        labels = json.load(f)
    return X, X_flip, d["y"], d["video"], videos, labels


def clip_probs(win_probs, video_idx, n_videos):
    out = np.full((n_videos, win_probs.shape[1]), np.nan)
    for v in range(n_videos):
        m = video_idx == v
        if m.any():
            out[v] = win_probs[m].mean(0)
    return out


# ---------------------------------------------------------------- evaluation
def run_experiment(name):
    from sklearn.metrics import accuracy_score, f1_score

    cfg = EXPERIMENTS[name]
    X, X_flip, y, vidx, videos, labels = load_experiment_data(cfg)
    classes = sorted(labels, key=labels.get)
    C, V = len(classes), len(videos)
    fold_v = np.array([int(v["fold"]) for v in videos])
    y_v = np.array([int(v["label"]) for v in videos])
    fold_w = fold_v[vidx]
    print(f"\n=== {name}: {cfg['change']}\n    input {X.shape}  flip-augment={cfg['flip']}")

    per_seed, oof_all, curves = [], [], []
    for seed in SEEDS:
        oof = np.zeros((len(y), C))
        train_acc = []
        for k in sorted(set(fold_v)):
            tr, va = fold_w != k, fold_w == k
            X_tr, y_tr = X[tr], y[tr]
            if cfg["flip"] == "swap":
                X_tr = np.concatenate([X_tr, X_flip[tr]])
                y_tr = np.concatenate([y_tr, mirror_labels(y_tr, labels)])
            elif cfg["flip"]:
                X_tr, y_tr = np.concatenate([X_tr, X_flip[tr]]), np.concatenate([y_tr, y_tr])
            _, hist, probs = train_one(cfg, X_tr, y_tr, X[va], y[va], seed, C)
            oof[va] = probs
            train_acc.append(hist["train_acc"][-1])
            curves.append(hist)
        cp = clip_probs(oof, vidx, V)
        ok = ~np.isnan(cp[:, 0])
        per_seed.append({
            "window_acc": accuracy_score(y, oof.argmax(1)),
            "window_macro_f1": f1_score(y, oof.argmax(1), average="macro"),
            "clip_acc": accuracy_score(y_v[ok], cp[ok].argmax(1)),
            "clip_macro_f1": f1_score(y_v[ok], cp[ok].argmax(1), average="macro"),
            "train_acc": float(np.mean(train_acc)),
            "per_class_f1": f1_score(y, oof.argmax(1), average=None, labels=range(C)).tolist(),
        })
        oof_all.append(oof)
        print(f"    seed {seed}: window acc {per_seed[-1]['window_acc']:.3f}  macro-F1 {per_seed[-1]['window_macro_f1']:.3f}"
              f" | clip acc {per_seed[-1]['clip_acc']:.3f} | train acc {per_seed[-1]['train_acc']:.3f}")

    def ms(key):
        a = np.array([s[key] for s in per_seed])
        return {"mean": float(a.mean()), "std": float(a.std())}

    summary = {k: ms(k) for k in ("window_acc", "window_macro_f1", "clip_acc", "clip_macro_f1", "train_acc")}
    summary["gap_train_minus_val"] = summary["train_acc"]["mean"] - summary["window_acc"]["mean"]
    summary["per_class_f1"] = dict(zip(classes, np.mean([s["per_class_f1"] for s in per_seed], 0).round(4).tolist()))

    # seed-averaged out-of-fold probabilities -> confusion matrices and per-clip table
    oof_mean = np.mean(oof_all, 0)
    cp = clip_probs(oof_mean, vidx, V)
    out_dir = RESULTS_DIR / name
    out_dir.mkdir(parents=True, exist_ok=True)
    cm_w = save_confusion(y, oof_mean.argmax(1), classes, out_dir / "confusion_matrix_window.png",
                          f"{name} window-level (out-of-fold, {len(y)} windows)")
    ok = ~np.isnan(cp[:, 0])
    cm_c = save_confusion(y_v[ok], cp[ok].argmax(1), classes, out_dir / "confusion_matrix_clip.png",
                          f"{name} clip-level (out-of-fold, {ok.sum()} clips)")
    save_curves(curves, out_dir / "learning_curve.png", name)

    win_correct = (oof_mean.argmax(1) == y)
    # window-level out-of-fold predictions (seed-averaged), in time order within each clip
    with open(out_dir / "predictions_window.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["stem", "class", "window", "start_s", "pred", "correct"] + [f"p_{c}" for c in classes])
        rate = {i: (30.0 if cfg["variant"] != "raw" else float(v["fps"])) for i, v in enumerate(videos)}
        k_in_clip = {}
        for n in range(len(y)):
            i = int(vidx[n])
            k = k_in_clip.get(i, 0)
            k_in_clip[i] = k + 1
            w.writerow([videos[i]["stem"], videos[i]["class"], k, round(k * 15 / rate[i], 3),
                        classes[int(oof_mean[n].argmax())], int(win_correct[n])]
                       + [round(float(p), 4) for p in oof_mean[n]])
    with open(out_dir / "predictions_clip.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["stem", "class", "source", "view", "fps", "group_id", "fold", "n_windows",
                    "window_acc", "pred", "correct"] + [f"p_{c}" for c in classes])
        for i, v in enumerate(videos):
            m = vidx == i
            pred = classes[int(np.argmax(cp[i]))] if ok[i] else ""
            w.writerow([v["stem"], v["class"], v["source"], v["view"], v["fps"], v["group_id"], v["fold"],
                        int(m.sum()), round(float(win_correct[m].mean()), 3) if m.any() else "",
                        pred, int(pred == v["class"])] + [round(float(p), 3) for p in cp[i]])

    # diagnostics: where does it fail?
    def group_acc(key):
        res = {}
        for val in sorted(set(v[key] for v in videos)):
            m = np.array([v[key] == val for v in videos]) & ok
            res[val] = {"clips": int(m.sum()), "clip_acc": round(float((cp[m].argmax(1) == y_v[m]).mean()), 3)}
        return res

    win_maxp = oof_mean.max(axis=1)
    wrong_m = ~win_correct
    conf_diag = {
        "mean_conf_correct": round(float(win_maxp[win_correct].mean()), 4) if win_correct.any() else 0.0,
        "mean_conf_wrong": round(float(win_maxp[wrong_m].mean()), 4) if wrong_m.any() else 0.0,
        "frac_wrong_over_080": round(float((win_maxp[wrong_m] > 0.80).mean()), 4) if wrong_m.any() else 0.0,
        "n_wrong_windows": int(wrong_m.sum()),
    }
    diag = {"clip_acc_by_source": group_acc("source"), "clip_acc_by_view": group_acc("view"),
            "clip_acc_by_framing": group_acc("framing") if "framing" in videos[0] else {},
            "confidence": conf_diag,
            "confusion_window": cm_w.tolist(), "confusion_clip": cm_c.tolist(), "classes": classes}
    off = cm_w.copy()
    np.fill_diagonal(off, 0)
    i, j = np.unravel_index(off.argmax(), off.shape)
    diag["most_confused_window"] = f"{classes[i]} -> {classes[j]} ({off[i, j]} windows)"

    # final model on all clips for the demo (p4)
    X_all, y_all = X, y
    if cfg["flip"] == "swap":
        X_all = np.concatenate([X, X_flip])
        y_all = np.concatenate([y, mirror_labels(y, labels)])
    elif cfg["flip"]:
        X_all, y_all = np.concatenate([X, X_flip]), np.concatenate([y, y])
    model, _, _ = train_one(cfg, X_all, y_all, X[:0], y[:0], SEEDS[0], C)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "config": cfg, "labels": labels,
                "seq_len": int(X.shape[1]), "n_feat": int(X.shape[2])}, MODEL_DIR / f"{name}.pth")
    if name == FINAL_EXPERIMENT:
        shutil.copy(MODEL_DIR / f"{name}.pth", MODEL_DIR / "final_model.pth")

    result = {"experiment": name, "config": cfg, "n_windows": int(len(y)), "n_clips": int(ok.sum()),
              "input_shape": list(X.shape[1:]), "metrics": summary, "per_seed": per_seed, "diagnostics": diag}
    with open(out_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print(f"  -> window macro-F1 {summary['window_macro_f1']['mean']:.3f}±{summary['window_macro_f1']['std']:.3f}"
          f" | clip acc {summary['clip_acc']['mean']:.3f} | train acc {summary['train_acc']['mean']:.3f}"
          f" | most confused: {diag['most_confused_window']}")
    print(f"     by source:  {diag['clip_acc_by_source']}")
    print(f"     by framing: {diag['clip_acc_by_framing']}")
    print(f"     overconf:   wrong={conf_diag['n_wrong_windows']}  mean_wrong_p={conf_diag['mean_conf_wrong']:.3f}  P(p>0.8|wrong)={conf_diag['frac_wrong_over_080']:.1%}")
    return result


def save_confusion(y_true, y_pred, classes, path, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix

    cm = confusion_matrix(y_true, y_pred, labels=range(len(classes)))
    fig, ax = plt.subplots(figsize=(4.8, 4.2))
    ConfusionMatrixDisplay(cm, display_labels=classes).plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title(title, fontsize=9)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return cm


def save_curves(curves, path, name):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ep = np.arange(1, EPOCHS + 1)
    with open(path.parent / "curves.json", "w", encoding="utf-8") as f:
        json.dump({k: np.mean([h[k] for h in curves], 0).round(4).tolist()
                   for k in ("train_loss", "train_acc", "val_loss", "val_acc")}, f)
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
    for ax, key in zip(axes, ("loss", "acc")):
        for split, color in (("train", "#2a6fdb"), ("val", "#e07b39")):
            a = np.array([h[f"{split}_{key}"] for h in curves])
            ax.plot(ep, a.mean(0), color=color, label=split)
            ax.fill_between(ep, a.mean(0) - a.std(0), a.mean(0) + a.std(0), color=color, alpha=0.15)
        ax.set_xlabel("epoch")
        ax.set_title(f"{name} {key} (mean ± std over folds × seeds)", fontsize=9)
        ax.grid(alpha=0.3)
        ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def write_summary():
    rows = []
    for name in EXPERIMENTS:
        p = RESULTS_DIR / name / "metrics.json"
        if p.exists():
            rows.append(json.load(open(p, encoding="utf-8")))
    lines = ["| Exp | Change | Input | Window acc | Window macro-F1 | Clip acc | Train acc | Train−Val gap |",
             "|---|---|---|---:|---:|---:|---:|---:|"]
    for r in rows:
        m = r["metrics"]
        f = lambda k: f"{m[k]['mean']:.3f} ± {m[k]['std']:.3f}"
        lines.append(f"| {r['experiment']} | {r['config']['change']} | {tuple(r['input_shape'])} | {f('window_acc')} | "
                     f"{f('window_macro_f1')} | {f('clip_acc')} | {m['train_acc']['mean']:.3f} | "
                     f"{m['gap_train_minus_val']:.3f} |")
    (RESULTS_DIR / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n" + "\n".join(lines))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", default="all", help="experiment name, comma list, or 'all'")
    args = ap.parse_args()
    torch.set_num_threads(4)
    names = list(EXPERIMENTS) if args.exp == "all" else args.exp.split(",")
    for n in names:
        run_experiment(n)
    write_summary()


if __name__ == "__main__":
    main()
