import os
import subprocess
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import mediapipe as mp

ROOT = Path(__file__).resolve().parent.parent
RAW_VIDEO_DIR = ROOT / "data" / "raw_videos"
RAW_KEYPOINT_DIR = ROOT / "data" / "raw_keypoints"
TEST_VIDEO_DIR = ROOT / "data" / "test_videos"
TEST_KEYPOINT_DIR = ROOT / "data" / "test_keypoints"


def probe_frame_pts(video_path: Path):
    """ffprobe로 원본 영상의 프레임별 PTS(초)를 추출한다."""
    cmd = [
        "ffprobe", "-v", "error", "-select_streams", "v:0",
        "-show_entries", "frame=best_effort_timestamp_time",
        "-of", "csv=p=0", str(video_path),
    ]
    try:
        out = subprocess.check_output(cmd, text=True, timeout=15)
        pts = [float(x) for x in out.splitlines() if x.strip() and x.strip() != "N/A"]
        return np.asarray(pts, dtype=np.float64)
    except Exception:
        return np.asarray([], dtype=np.float64)


def extract_3d_keypoints(video_path: Path, out_dir: Path, pose_model):
    cap = cv2.VideoCapture(str(video_path))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    pose_rows = []
    observed_mask = []

    frame_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        res = pose_model.process(rgb)

        if res.pose_world_landmarks:
            observed_mask.append(True)
            for lm_id, lm in enumerate(res.pose_world_landmarks.landmark):
                pose_rows.append([
                    frame_idx,
                    lm_id,
                    lm.x,
                    -lm.y,  # Unity/3D 상하 축 반전
                    lm.z,
                    lm.visibility,
                ])
        else:
            observed_mask.append(False)

        frame_idx += 1
    cap.release()

    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{video_path.stem}.npz"
    arr = np.asarray(pose_rows, dtype=np.float64) if pose_rows else np.zeros((0, 6), dtype=np.float64)
    pts_sec = probe_frame_pts(video_path)
    if len(pts_sec) != frame_idx:
        pts_sec = np.arange(frame_idx, dtype=np.float64) / max(fps, 1.0)

    np.savez_compressed(
        out_path,
        data=arr,
        fps=np.float64(fps),
        total_frames=np.int64(frame_idx),
        observed_mask=np.asarray(observed_mask, dtype=bool),
        pts_sec=pts_sec,
    )
    det_frames = int(sum(observed_mask))
    det_rate = det_frames / max(1, frame_idx)
    print(f"Saved {out_path.relative_to(ROOT)} | {det_frames}/{frame_idx} frames ({det_rate*100:.1f}%) | fps={fps:.2f}")
    return det_frames, frame_idx, fps


def _worker_extract(args):
    vp_str, out_dir_str = args
    vp = Path(vp_str)
    out_dir = Path(out_dir_str)
    with mp.solutions.pose.Pose(
        static_image_mode=False,
        model_complexity=2,
        smooth_landmarks=True,
        enable_segmentation=False,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    ) as pose_model:
        return extract_3d_keypoints(vp, out_dir, pose_model)


def process_split(video_root: Path, out_root: Path, split_name: str, max_workers: int = 4):
    if not video_root.exists():
        return
    jobs = []
    skipped = 0
    for cls_dir in sorted(p for p in video_root.iterdir() if p.is_dir() and not p.name.startswith("_")):
        vids = sorted(cls_dir.glob("*.mp4"))
        if not vids:
            continue
        for vp in vids:
            out_npz = out_root / cls_dir.name / f"{vp.stem}.npz"
            if out_npz.exists():
                skipped += 1
                continue
            jobs.append((str(vp), str(out_root / cls_dir.name)))
    print(f"[{split_name}] Pending: {len(jobs)}, Skipped existing: {skipped}")
    if jobs:
        with ProcessPoolExecutor(max_workers=max_workers) as ex:
            futs = [ex.submit(_worker_extract, j) for j in jobs]
            for fut in as_completed(futs):
                fut.result()
    print(f"[{split_name}] Completed: {len(jobs) + skipped} files")


def main():
    process_split(RAW_VIDEO_DIR, RAW_KEYPOINT_DIR, "TRAIN/VAL")
    process_split(TEST_VIDEO_DIR, TEST_KEYPOINT_DIR, "TEST")


if __name__ == "__main__":
    main()
