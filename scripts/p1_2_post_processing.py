import os
import sys
import json
import numpy as np
import pandas as pd
from glob import glob

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from utils.viser_test import PoseViser
from utils.motion_postproc import load_raw_keypoints_with_vis, create_enhanced_target

RAW_KEYPOINTS_DIR = os.path.join(ROOT, "data", "raw_keypoints")
MANIFEST_PATH = os.path.join(ROOT, "data", "raw_videos", "video_manifest.json")
OUT_DIR = os.path.join(ROOT, "data", "processed")

os.makedirs(OUT_DIR, exist_ok=True)


def load_raw_keypoints(npz_path):
    """Load BlazePose raw data (T,33,3)."""
    data = np.load(npz_path, allow_pickle=True)["data"]
    df = pd.DataFrame(data, columns=["frame","landmark","x","y","z","visibility"])

    pts_seq = []

    for f, group in df.groupby("frame"):
        group = group.sort_values("landmark")
        pts = group[["x","y","z"]].values  # (33,3)
        pts_seq.append(pts)

    return np.array(pts_seq)   # (T,33,3)


def create_height_corrected_target(raw_seq):
    """
    raw_seq: (T,33,3)
    Return target height corrected (T,33,3)
    """

    seq = raw_seq.copy()

    # BlazePose foot joints
    LEFT_FOOT = 31
    RIGHT_FOOT = 32

    # 모든 프레임에서 발의 y값 중 최소값 → ground level
    foot_y = np.minimum(seq[:, LEFT_FOOT, 1], seq[:, RIGHT_FOOT, 1])
    
    # reshape to (T,1) → broadcast to (T,33)
    frame_ground = foot_y[:, None]

    # 전체 시퀀스를 ground=0으로 맞춤
    seq[:, :, 1] -= frame_ground

    # 땅 아래(-)로 떨어지지 않게 clamp
    seq[:, :, 1] = np.maximum(seq[:, :, 1], 0)

    return seq


def export_unity_csv(motion, output_path, visibility=None, frame_ids=None):
    """
    motion: (T, 33, 3)
    Export Unity-compatible CSV.
    """
    # visibility 미지정 시 Unity 로더 호환 기본값(1.0) 기록

    T, n_landmarks, _ = motion.shape

    rows = []

    for t in range(T):
        f_out = int(frame_ids[t]) if frame_ids is not None else t
        for landmark in range(n_landmarks):

            x, y, z = motion[t, landmark]
            vis_out = float(visibility[t, landmark]) if visibility is not None else 1.0

            rows.append([
                f_out,
                landmark,
                float(x),
                float(y),
                float(z),
                vis_out
            ])

    df = pd.DataFrame(
        rows,
        columns=[
            "frame",
            "landmark",
            "x",
            "y",
            "z",
            "visibility"
        ]
    )

    output_path = os.path.abspath(output_path)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    df.to_csv(
        output_path,
        index=False,
        encoding="utf-8"
    )

    print(f"Unity CSV saved: {output_path} (Frames: {T})")


def _load_fps_lookup():
    fps_lookup = {}
    if os.path.exists(MANIFEST_PATH):
        with open(MANIFEST_PATH, encoding="utf-8") as fh:
            manifest = json.load(fh)
        for cls_items in manifest.values():
            for it in cls_items:
                stem = os.path.splitext(it["filename"])[0]
                fps_lookup[stem] = float(it.get("fps") or 30.0)
    return fps_lookup


def main():
    fps_lookup = _load_fps_lookup()
    paths = sorted(glob(f"{RAW_KEYPOINTS_DIR}/**/*.npz", recursive=True))
    print(f"Found {len(paths)} raw keypoint files")

    for path in paths:
        base = os.path.basename(path).replace(".npz", "")
        cls_name = os.path.basename(os.path.dirname(path))
        fps = fps_lookup.get(base, 30.0)

        raw_cls_dir = os.path.join(OUT_DIR, "raw", cls_name)
        target_cls_dir = os.path.join(OUT_DIR, "target", cls_name)
        enhanced_cls_dir = os.path.join(OUT_DIR, "enhanced", cls_name)
        os.makedirs(raw_cls_dir, exist_ok=True)
        os.makedirs(target_cls_dir, exist_ok=True)
        os.makedirs(enhanced_cls_dir, exist_ok=True)

        # 1) Load raw BlazePose sequence (+ visibility)
        raw_seq, vis_seq = load_raw_keypoints_with_vis(path)
        np.save(os.path.join(raw_cls_dir, f"{base}_raw.npy"), raw_seq)

        # 2) Provided baseline height-corrected target
        target_seq = create_height_corrected_target(raw_seq)
        np.save(os.path.join(target_cls_dir, f"{base}_target.npy"), target_seq)
        export_unity_csv(target_seq, os.path.join(OUT_DIR, "baseline_csv", f"{base}_target.csv"))

        # 3) Optional Bonus: 4-Stage Enhanced Post-Processing
        enhanced_seq = create_enhanced_target(raw_seq, vis_seq=vis_seq, fps=fps)
        np.save(os.path.join(enhanced_cls_dir, f"{base}_enhanced.npy"), enhanced_seq)
        export_unity_csv(enhanced_seq, os.path.join(OUT_DIR, "enhanced_csv", f"{base}_enhanced.csv"))

    print("\nDone processing all keypoint files (Baseline + Enhanced Bonus).")


if __name__ == "__main__":
    main()
