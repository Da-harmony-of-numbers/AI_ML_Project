"""Step 2-1. Pre-processing of the extracted keypoints.

Writes three versions of every clip to data/processed/<variant>/<Class>/<stem>.npy, shape (T, 33, 3):
  raw       detected frames at the source frame rate (what the provided baseline feeds to p2)
  r30       resampled to 30 Hz on the decoded frame timestamps (PTS); undetected frames interpolated
  r30_post  r30 + 4-stage motion post-processing from Assignment 03
            (low-visibility/spike interpolation, ground alignment, Savitzky-Golay smoothing, bone lengths)

Clip metadata (class, group, fps, source) is read from data/manifests/video_manifest.csv.
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from utils.motion_postproc import create_enhanced_target
from utils.pose_data import (PROCESSED_DIR, ROOT as DATA_ROOT, TARGET_HZ, load_keypoints,
                             load_manifest, resample_uniform)

VARIANTS = ("raw", "r30", "r30_post")


def process_clip(npz_path):
    pts, vis, t_sec, _ = load_keypoints(npz_path)
    r30, vis30 = resample_uniform(pts, vis, t_sec, hz=TARGET_HZ)
    post = create_enhanced_target(r30, vis_seq=vis30, fps=TARGET_HZ)
    return {"raw": pts, "r30": r30, "r30_post": post}


def main():
    rows = load_manifest()
    print(f"{len(rows)} clips in manifest")
    for r in rows:
        npz_path = DATA_ROOT / r["npz_relpath"]
        stem = npz_path.stem
        out = process_clip(npz_path)
        for v in VARIANTS:
            d = PROCESSED_DIR / v / r["class"]
            d.mkdir(parents=True, exist_ok=True)
            np.save(d / f"{stem}.npy", out[v].astype(np.float32))
        print(f"  {r['class']:13s} {stem:34s} fps={float(r['fps']):5.2f}  "
              f"raw={len(out['raw']):4d}f  r30={len(out['r30']):4d}f")
    print(f"\nSaved {', '.join(VARIANTS)} to {PROCESSED_DIR}")


if __name__ == "__main__":
    main()
