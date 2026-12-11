"""Step 2-2. Leakage-free split and 30-frame windows.

Split: every clip of one person (manifest `group_id`) goes to the same fold, so the same person never
appears in both training and validation. 5 folds, stratified by class (StratifiedGroupKFold, seed 42).
All experiments in p3 use these identical folds.

Outputs in data/dataset/:
  labels.json                class -> id (folder names sorted: Clap=0, Swipe-Left=1, Swipe-Right=2)
  videos.csv                 one row per clip: id, stem, class, label, group_id, source, view, framing, fps, fold
  windows_<variant>.npz      W (N,30,33,3) coordinates, W_flip (mirrored copy, used for training folds only),
                             y (N,), video (N,) index into videos.csv
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from utils.pose_data import (DATASET_DIR, PROCESSED_DIR, SEQ_LENGTH, STRIDE, class_names,
                             load_manifest, mirror, window_starts)

VARIANTS = ("raw", "r30", "r30_post")
N_FOLDS = 5
SPLIT_SEED = 42


def main():
    DATASET_DIR.mkdir(parents=True, exist_ok=True)
    classes = class_names()
    labels = {c: i for i, c in enumerate(classes)}
    with open(DATASET_DIR / "labels.json", "w", encoding="utf-8") as f:
        json.dump(labels, f, indent=2, ensure_ascii=False)

    rows = sorted(load_manifest(), key=lambda r: (labels[r["class"]], r["filename"]))
    y_vid = np.array([labels[r["class"]] for r in rows])
    groups = np.array([r["group_id"] for r in rows])
    fold = np.full(len(rows), -1)
    sgkf = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=SPLIT_SEED)
    for k, (_, val_idx) in enumerate(sgkf.split(np.zeros(len(rows)), y_vid, groups)):
        fold[val_idx] = k

    with open(DATASET_DIR / "videos.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "stem", "class", "label", "group_id", "source", "view", "framing", "fps", "fold"])
        for i, r in enumerate(rows):
            w.writerow([i, Path(r["filename"]).stem, r["class"], labels[r["class"]], r["group_id"],
                        r["source_platform"], r["view_angle"], r.get("framing", "unknown"), r["fps"], fold[i]])

    print("Labels:", labels)
    for k in range(N_FOLDS):
        m = fold == k
        print(f"  fold {k}: {m.sum():2d} clips  per class {np.bincount(y_vid[m], minlength=len(classes)).tolist()}"
              f"  groups {sorted(set(groups[m]))}")

    for v in VARIANTS:
        W, y, vid = [], [], []
        for i, r in enumerate(rows):
            seq = np.load(PROCESSED_DIR / v / r["class"] / f"{Path(r['filename']).stem}.npy")
            starts = window_starts(len(seq))
            if not starts:
                print(f"  [{v}] skipped (shorter than {SEQ_LENGTH} frames): {r['filename']}")
                continue
            for s in starts:
                W.append(seq[s:s + SEQ_LENGTH])
                y.append(labels[r["class"]])
                vid.append(i)
        W = np.asarray(W, dtype=np.float32)
        np.savez_compressed(DATASET_DIR / f"windows_{v}.npz", W=W, W_flip=mirror(W).astype(np.float32),
                            y=np.asarray(y, dtype=np.int64), video=np.asarray(vid, dtype=np.int64))
        print(f"  windows_{v}.npz: {W.shape}  per class {np.bincount(y, minlength=len(classes)).tolist()}")

    print(f"\nwindow = {SEQ_LENGTH} frames, stride = {STRIDE}. Saved to {DATASET_DIR}")


if __name__ == "__main__":
    main()
