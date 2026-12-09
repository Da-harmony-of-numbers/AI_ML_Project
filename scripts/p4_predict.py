"""Predict the action of one keypoint file with a trained checkpoint, then show it in Viser.

    python scripts/p4_predict.py --input data/test_keypoints/Pick-Up/<file>.npz
    python scripts/p4_predict.py --input <file>.npz --ckpt checkpoints/exp0.pth --no-viser

The checkpoint stores its experiment config, so the input goes through the same pre-processing
(raw / 30 Hz resampling) and features as in training. Window probabilities are averaged over the clip.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from p3_train_mlp import build_model
from utils.motion_postproc import create_enhanced_target
from utils.pose_data import SEQ_LENGTH, TARGET_HZ, load_keypoints, make_features, resample_uniform, window_starts

DEFAULT_CKPT = ROOT / "checkpoints" / "final_model.pth"


def preprocess(npz_path, variant):
    pts, vis, t_sec, fps = load_keypoints(npz_path)
    if variant == "raw":
        return pts, fps
    seq, vis30 = resample_uniform(pts, vis, t_sec, hz=TARGET_HZ)
    if variant == "r30_post":
        seq = create_enhanced_target(seq, vis_seq=vis30, fps=TARGET_HZ)
    return seq, TARGET_HZ


def predict(npz_path, ckpt_path):
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg, labels = ckpt["config"], ckpt["labels"]
    classes = sorted(labels, key=labels.get)
    model = build_model(cfg, ckpt["seq_len"], ckpt["n_feat"], len(classes))
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    motion, fps = preprocess(npz_path, cfg["variant"])
    starts = window_starts(len(motion))
    if not starts:
        raise ValueError(f"Clip is shorter than {SEQ_LENGTH} frames after pre-processing.")
    windows = np.stack([motion[s:s + SEQ_LENGTH] for s in starts])
    X = torch.from_numpy(make_features(cfg["feature"], windows))
    with torch.no_grad():
        probs = torch.softmax(model(X), 1).numpy()
    return motion, fps, starts, probs, classes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="keypoint .npz from p1_create_raw_keypoints.py")
    ap.add_argument("--ckpt", default=str(DEFAULT_CKPT))
    ap.add_argument("--no-viser", action="store_true", help="print predictions only")
    args = ap.parse_args()

    motion, fps, starts, probs, classes = predict(Path(args.input), Path(args.ckpt))
    avg = probs.mean(0)
    pred = classes[int(avg.argmax())]

    print(f"\nInput: {Path(args.input).name}  ({len(motion)} frames at {fps:.1f} Hz, {len(starts)} windows)")
    print(f"Checkpoint: {Path(args.ckpt).name}")
    print("\nPer window (start time s: predicted, confidence):")
    for s, p in zip(starts, probs):
        print(f"  {s / fps:6.2f}s  {classes[int(p.argmax())]:13s} {p.max():.2f}")
    print("\nClip probabilities:")
    for c, p in zip(classes, avg):
        print(f"  {c:13s} {p:.4f}")
    print(f"\nPredicted action: {pred}")

    if not args.no_viser:
        from utils.viser_test import PoseViser
        vis = PoseViser(fps=int(round(fps)))
        vis.server.gui.add_text("Predicted Action", initial_value=pred, disabled=True)
        vis.server.gui.add_number("Confidence", initial_value=float(avg.max()), disabled=True)
        vis.play_sequence(motion)


if __name__ == "__main__":
    main()
