"""Inference, one-time independent test evaluation, and OpenCV MP4 demo overlay.

Usage:
  1) Single keypoint file (terminal + optional Viser 3D viewer):
       python scripts/p4_predict.py --input data/test_keypoints/Clap/test_clap_01_front.npz --no-viser

  2) One-time independent test evaluation (Baseline Exp 0 vs Frozen Final Model):
       python scripts/p4_predict.py --eval-test

  3) Single-clip OpenCV MP4 overlay with optional privacy background/face blur:
       python scripts/p4_predict.py --input data/test_keypoints/Clap/test_clap_01_front.npz \
           --video data/test_videos/Clap/test_clap_01_front.mp4 \
           --out outputs/overlay_clap_01.mp4 --blur-bg

  4) Compile 1-3 min E-class demo video (unseen test clips, all classes + failure scene, no model slides):
       python scripts/p4_predict.py --build-demo --out outputs/demo_final.mp4 --blur-bg
"""
import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from p3_train_mlp import build_model
from utils.motion_postproc import create_enhanced_target
from utils.pose_data import (SEQ_LENGTH, STRIDE, TARGET_HZ, load_keypoints, make_features,
                             resample_uniform, window_starts)

DEFAULT_CKPT = ROOT / "checkpoints" / "final_model.pth"
BASELINE_CKPT = ROOT / "checkpoints" / "exp0.pth"
TEST_MANIFEST = ROOT / "data" / "manifests" / "test_manifest.csv"
TEST_EVAL_DIR = ROOT / "results" / "test_eval"

UPPER_EDGES = [
    (11, 12), (11, 13), (13, 15), (15, 17), (15, 19), (15, 21),
    (12, 14), (14, 16), (16, 18), (16, 20), (16, 22),
]
CLASS_BGR = {
    "Clap": (224, 125, 37),         # blue (#257de0)
    "Swipe-Left": (48, 114, 244),   # orange (#f47230)
    "Swipe-Right": (148, 184, 0),   # teal (#00b894)
}


def load_ckpt(ckpt_path):
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg, labels = ckpt["config"], ckpt["labels"]
    classes = sorted(labels, key=labels.get)
    model = build_model(cfg, ckpt["seq_len"], ckpt["n_feat"], len(classes))
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, cfg, labels, classes


def preprocess(npz_path, variant):
    pts, vis, t_sec, fps = load_keypoints(npz_path)
    if variant == "raw":
        return pts, fps
    seq, vis30 = resample_uniform(pts, vis, t_sec, hz=TARGET_HZ)
    if variant == "r30_post":
        seq = create_enhanced_target(seq, vis_seq=vis30, fps=TARGET_HZ)
    return seq, TARGET_HZ


def predict(npz_path, ckpt_path, stride=STRIDE):
    model, cfg, _, classes = load_ckpt(ckpt_path)
    motion, fps = preprocess(npz_path, cfg["variant"])
    starts = window_starts(len(motion), seq_length=SEQ_LENGTH, stride=stride)
    if not starts:
        raise ValueError(f"Clip is shorter than {SEQ_LENGTH} frames after pre-processing: {npz_path}")
    windows = np.stack([motion[s:s + SEQ_LENGTH] for s in starts])
    X = torch.from_numpy(make_features(cfg["feature"], windows))
    with torch.no_grad():
        probs = torch.softmax(model(X), 1).numpy()
    return motion, fps, starts, probs, classes


# ------------------------------------------------------------------ one-time independent test evaluation
def eval_test(baseline_ckpt=BASELINE_CKPT, final_ckpt=DEFAULT_CKPT, out_dir=TEST_EVAL_DIR):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(TEST_MANIFEST, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    models = {"baseline_exp0": Path(baseline_ckpt), "final_model": Path(final_ckpt)}
    results = {}
    clip_records = {r["filename"]: dict(r) for r in rows}
    win_rows = []

    for tag, ckpt_path in models.items():
        _, cfg, labels, classes = load_ckpt(ckpt_path)
        y_c_true, y_c_pred, y_w_true, y_w_pred = [], [], [], []
        by_view = {}
        for r in rows:
            npz_path = ROOT / r["npz_relpath"]
            true_cls = r["class"]
            true_id = labels[true_cls]
            motion, fps, starts, probs, _ = predict(npz_path, ckpt_path, stride=STRIDE)
            avg = probs.mean(0)
            pred_id = int(avg.argmax())
            pred_cls = classes[pred_id]
            conf = float(avg[pred_id])
            win_acc = float((probs.argmax(1) == true_id).mean())

            y_c_true.append(true_id)
            y_c_pred.append(pred_id)
            y_w_true.extend([true_id] * len(probs))
            y_w_pred.extend(probs.argmax(1).tolist())

            v = r["view_angle"]
            by_view.setdefault(v, []).append(int(pred_id == true_id))

            rec = clip_records[r["filename"]]
            rec[f"{tag}_pred"] = pred_cls
            rec[f"{tag}_conf"] = round(conf, 4)
            rec[f"{tag}_correct"] = int(pred_id == true_id)
            rec[f"{tag}_win_acc"] = round(win_acc, 4)
            rec[f"{tag}_n_win"] = len(probs)
            for ci, c in enumerate(classes):
                rec[f"{tag}_p_{c}"] = round(float(avg[ci]), 4)

            for wi, (s, p) in enumerate(zip(starts, probs)):
                win_rows.append({
                    "model": tag, "stem": Path(r["filename"]).stem, "class": true_cls,
                    "view_angle": v, "window": wi, "start_s": round(s / fps, 3),
                    "pred": classes[int(p.argmax())], "conf": round(float(p.max()), 4),
                    "correct": int(int(p.argmax()) == true_id),
                    **{f"p_{c}": round(float(p[ci]), 4) for ci, c in enumerate(classes)},
                })

        cm_c = confusion_matrix(y_c_true, y_c_pred, labels=range(len(classes)))
        cm_w = confusion_matrix(y_w_true, y_w_pred, labels=range(len(classes)))
        results[tag] = {
            "checkpoint": ckpt_path.name,
            "config": cfg,
            "n_clips": len(y_c_true),
            "n_windows": len(y_w_true),
            "clip_acc": round(float(accuracy_score(y_c_true, y_c_pred)), 4),
            "clip_macro_f1": round(float(f1_score(y_c_true, y_c_pred, average="macro")), 4),
            "clip_per_class_f1": dict(zip(classes, np.round(f1_score(y_c_true, y_c_pred, average=None, labels=range(len(classes))), 4).tolist())),
            "window_acc": round(float(accuracy_score(y_w_true, y_w_pred)), 4),
            "window_macro_f1": round(float(f1_score(y_w_true, y_w_pred, average="macro")), 4),
            "window_per_class_f1": dict(zip(classes, np.round(f1_score(y_w_true, y_w_pred, average=None, labels=range(len(classes))), 4).tolist())),
            "clip_acc_by_view": {v: {"clips": len(a), "correct": int(sum(a)), "clip_acc": round(float(np.mean(a)), 4)}
                                 for v, a in sorted(by_view.items())},
            "confusion_clip": cm_c.tolist(),
            "confusion_window": cm_w.tolist(),
            "classes": classes,
        }

    with open(out_dir / "test_metrics.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    clip_list = list(clip_records.values())
    with open(out_dir / "test_predictions_clip.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(clip_list[0].keys()))
        w.writeheader()
        w.writerows(clip_list)

    with open(out_dir / "test_predictions_window.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(win_rows[0].keys()))
        w.writeheader()
        w.writerows(win_rows)

    # Side-by-side clip & window confusion matrix comparison
    classes = results["final_model"]["classes"]
    fig, axes = plt.subplots(2, 2, figsize=(9.2, 7.6), dpi=160)
    specs = [
        (axes[0, 0], "baseline_exp0", "confusion_clip", "Baseline (Exp 0) — Test Clip-level (24 clips)"),
        (axes[0, 1], "final_model", "confusion_clip", "Final Model (Exp 10 MS-TCN) — Test Clip-level (24 clips)"),
        (axes[1, 0], "baseline_exp0", "confusion_window", "Baseline (Exp 0) — Test Window-level (148 win)"),
        (axes[1, 1], "final_model", "confusion_window", "Final Model (Exp 10 MS-TCN) — Test Window-level (148 win)"),
    ]
    for ax, tag, key, title in specs:
        cm = np.array(results[tag][key])
        pct = cm / np.maximum(cm.sum(1, keepdims=True), 1)
        ax.imshow(pct, cmap="Blues", vmin=0, vmax=1)
        for i in range(len(classes)):
            for j in range(len(classes)):
                val_txt = f"{pct[i, j]:.0%}\n({cm[i, j]})"
                color = "white" if pct[i, j] > 0.55 else ("#c0392b" if (i != j and cm[i, j] > 0) else "#191919")
                weight = "bold" if (i == j or cm[i, j] > 0) else "normal"
                ax.text(j, i, val_txt, ha="center", va="center", fontsize=9, color=color, fontweight=weight)
        ax.set_xticks(range(len(classes)), classes)
        ax.set_yticks(range(len(classes)), classes)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        acc = results[tag]["clip_acc" if "clip" in key else "window_acc"]
        f1 = results[tag]["clip_macro_f1" if "clip" in key else "window_macro_f1"]
        ax.set_title(f"{title}\nAcc {acc:.3f} | Macro-F1 {f1:.3f}", fontsize=9.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_dir / "test_confusion_compare.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    print("\n=== INDEPENDENT TEST EVALUATION (24 DIRECT-FILMED UNSEEN CLIPS) ===")
    for tag, res in results.items():
        print(f"\n[{tag}] ({res['checkpoint']})")
        print(f"  Clip:   Acc={res['clip_acc']:.4f}  Macro-F1={res['clip_macro_f1']:.4f}  Per-class={res['clip_per_class_f1']}")
        print(f"  Window: Acc={res['window_acc']:.4f}  Macro-F1={res['window_macro_f1']:.4f}  Per-class={res['window_per_class_f1']}")
        print(f"  By view: {res['clip_acc_by_view']}")
        print(f"  CM clip: {res['confusion_clip']}")
    print("\nPer-clip breakdown (Final vs Baseline):")
    for rec in clip_list:
        b_ok = "OK" if rec["baseline_exp0_correct"] else "MISS"
        f_ok = "OK" if rec["final_model_correct"] else "MISS"
        print(f"  {rec['filename']:28s} [{rec['view_angle']:10s}] GT={rec['class']:11s} | "
              f"Exp0={rec['baseline_exp0_pred']:11s}({b_ok:4s}) | "
              f"Final={rec['final_model_pred']:11s} {rec['final_model_conf']*100:5.1f}% ({f_ok:4s}) winAcc={rec['final_model_win_acc']:.2f}")
    print(f"\nSaved test evaluation to {out_dir}")
    return results, clip_list


# ------------------------------------------------------------------ OpenCV MP4 overlay with privacy blur
def _frame_probs(n_frames, starts, probs, seq_len=SEQ_LENGTH):
    """Smoothly map sliding-window probabilities onto every video frame."""
    C = probs.shape[1]
    acc = np.zeros((n_frames, C), dtype=np.float64)
    cnt = np.zeros((n_frames, 1), dtype=np.float64)
    for s, p in zip(starts, probs):
        e = min(s + seq_len, n_frames)
        acc[s:e] += p
        cnt[s:e] += 1.0
    valid = cnt[:, 0] > 0
    out = np.zeros((n_frames, C), dtype=np.float64)
    out[valid] = acc[valid] / cnt[valid]
    if not valid.all():
        first_valid = int(np.argmax(valid))
        out[:first_valid] = out[first_valid]
        last_valid = len(valid) - 1 - int(np.argmax(valid[::-1]))
        out[last_valid + 1:] = out[last_valid]
    return out


def render_overlay_clip(npz_path, video_path, ckpt_path, out_mp4, gt_class=None, view_label="",
                        blur_bg=True, blur_face=False):
    import cv2
    import mediapipe as mp

    # Dense sliding window (stride=3 -> 0.1s update) for live HUD + official stride=15 for clip verdict
    _, _, _, probs_eval, classes = predict(npz_path, ckpt_path, stride=STRIDE)
    clip_avg = probs_eval.mean(0)
    clip_pred = classes[int(clip_avg.argmax())]
    clip_conf = float(clip_avg.max())

    _, fps_m, starts_dense, probs_dense, _ = predict(npz_path, ckpt_path, stride=3)

    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_f = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    f_probs = _frame_probs(max(total_f, len(starts_dense) * 3 + SEQ_LENGTH), starts_dense, probs_dense)

    raw_tmp = Path(out_mp4).with_suffix(".raw.mp4")
    raw_tmp.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(raw_tmp), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

    pose = mp.solutions.pose.Pose(
        static_image_mode=False, model_complexity=1, enable_segmentation=blur_bg,
        smooth_landmarks=True, smooth_segmentation=True,
        min_detection_confidence=0.5, min_tracking_confidence=0.5,
    )

    idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        res = pose.process(rgb)

        canvas = frame.copy()
        if blur_bg and res.segmentation_mask is not None:
            mask = cv2.GaussianBlur(res.segmentation_mask, (15, 15), 0)
            alpha = np.clip((mask - 0.25) / 0.45, 0.0, 1.0)[..., None]
            bg_blur = cv2.GaussianBlur(frame, (65, 65), 28)
            # Subtle cool dim on blurred background so foreground & HUD pop
            bg_blur = (bg_blur * 0.80).astype(np.uint8)
            canvas = (frame * alpha + bg_blur * (1.0 - alpha)).astype(np.uint8)

        if res.pose_landmarks is not None:
            lms = res.pose_landmarks.landmark
            if blur_face:
                face_ids = (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10)
                fxs = [lms[i].x * w for i in face_ids]
                fys = [lms[i].y * h for i in face_ids]
                sh_px = abs(lms[11].x - lms[12].x) * w
                cx = int(0.5 * (min(fxs) + max(fxs)))
                cy = int(0.5 * (min(fys) + max(fys)) - 0.015 * h)
                rx = max(int((max(fxs) - min(fxs)) * 0.85), int(sh_px * 0.36), int(w * 0.085))
                ry = max(int((max(fys) - min(fys)) * 1.35), int(rx * 1.25))
                x1, y1 = max(0, cx - rx), max(0, cy - ry)
                x2, y2 = min(w, cx + rx), min(h, cy + ry)
                if x2 > x1 + 4 and y2 > y1 + 4:
                    roi = canvas[y1:y2, x1:x2]
                    roi_blur = cv2.GaussianBlur(roi, (71, 71), 32)
                    fmask = np.zeros((y2 - y1, x2 - x1), dtype=np.uint8)
                    cv2.ellipse(fmask, ((x2 - x1) // 2, (y2 - y1) // 2),
                                ((x2 - x1) // 2, (y2 - y1) // 2), 0, 0, 360, 255, -1)
                    fmask = cv2.GaussianBlur(fmask, (19, 19), 0).astype(np.float32)[..., None] / 255.0
                    canvas[y1:y2, x1:x2] = (roi_blur * fmask + roi * (1.0 - fmask)).astype(np.uint8)

            # Draw upper-body skeleton (11..22)
            for a, b in UPPER_EDGES:
                la, lb = lms[a], lms[b]
                if la.visibility > 0.35 and lb.visibility > 0.35:
                    pa = (int(la.x * w), int(la.y * h))
                    pb = (int(lb.x * w), int(lb.y * h))
                    cv2.line(canvas, pa, pb, (255, 220, 80), 3, cv2.LINE_AA)
            for j in range(11, 23):
                lj = lms[j]
                if lj.visibility > 0.35:
                    p = (int(lj.x * w), int(lj.y * h))
                    col = (80, 140, 255) if j in (15, 16) else (255, 255, 255)
                    r_px = 6 if j in (15, 16) else 4
                    cv2.circle(canvas, p, r_px, col, -1, cv2.LINE_AA)
                    cv2.circle(canvas, p, r_px, (30, 30, 30), 1, cv2.LINE_AA)

        # HUD panel (top-left)
        p_now = f_probs[min(idx, len(f_probs) - 1)]
        pred_now = classes[int(p_now.argmax())]
        conf_now = float(p_now.max())

        overlay = canvas.copy()
        panel_w, panel_h = 370, 178
        cv2.rectangle(overlay, (18, 18), (18 + panel_w, 18 + panel_h), (18, 22, 30), -1)
        cv2.addWeighted(overlay, 0.78, canvas, 0.22, 0, canvas)
        cv2.rectangle(canvas, (18, 18), (18 + panel_w, 18 + panel_h), (90, 100, 120), 1)

        # Live prediction header
        pred_col = CLASS_BGR.get(pred_now, (255, 255, 255))
        cv2.putText(canvas, f"PRED: {pred_now}", (32, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.82, pred_col, 2, cv2.LINE_AA)
        cv2.putText(canvas, f"{conf_now * 100:5.1f}%", (286, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.78, (245, 245, 245), 2, cv2.LINE_AA)

        # 3-class probability bars
        bar_x, bar_w, bar_h = 152, 165, 14
        for ci, c in enumerate(classes):
            by = 70 + ci * 28
            cv2.putText(canvas, c, (32, by + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (220, 225, 235), 1, cv2.LINE_AA)
            cv2.rectangle(canvas, (bar_x, by), (bar_x + bar_w, by + bar_h), (50, 56, 70), -1)
            fill = int(bar_w * float(p_now[ci]))
            cv2.rectangle(canvas, (bar_x, by), (bar_x + fill, by + bar_h), CLASS_BGR.get(c, (200, 200, 200)), -1)
            cv2.putText(canvas, f"{p_now[ci]*100:4.0f}%", (bar_x + bar_w + 8, by + 12),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.48, (210, 215, 225), 1, cv2.LINE_AA)

        # Clip-level verdict & GT badge
        if gt_class:
            is_ok = (clip_pred == gt_class)
            badge_col = (80, 205, 110) if is_ok else (70, 80, 240)
            status = "PASS" if is_ok else "FAIL (ERROR)"
            cv2.putText(canvas, f"GT: {gt_class}  |  Clip: {clip_pred} ({clip_conf*100:.0f}%)",
                        (32, 162), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (200, 208, 220), 1, cv2.LINE_AA)
            cv2.putText(canvas, status, (32, 184), cv2.FONT_HERSHEY_SIMPLEX, 0.54, badge_col, 2, cv2.LINE_AA)

        # Top-right clip tag (view + time)
        tag_txt = f"{view_label}  |  {idx / fps:4.1f}s" if view_label else f"{idx / fps:4.1f}s"
        (tw, th), _ = cv2.getTextSize(tag_txt, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
        ov2 = canvas.copy()
        cv2.rectangle(ov2, (w - tw - 36, 18), (w - 18, 52), (18, 22, 30), -1)
        cv2.addWeighted(ov2, 0.72, canvas, 0.28, 0, canvas)
        cv2.putText(canvas, tag_txt, (w - tw - 27, 41), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (235, 240, 248), 1, cv2.LINE_AA)

        writer.write(canvas)
        idx += 1

    cap.release()
    writer.release()
    pose.close()

    # Re-encode to H.264 yuv420p for universal QuickTime / E-class compatibility
    subprocess.run([
        "ffmpeg", "-y", "-i", str(raw_tmp),
        "-c:v", "libx264", "-preset", "fast", "-crf", "22", "-pix_fmt", "yuv420p",
        "-movflags", "+faststart", str(out_mp4),
    ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    raw_tmp.unlink(missing_ok=True)
    return clip_pred, clip_conf, (clip_pred == gt_class if gt_class else None)


def _make_title_card(out_mp4, title, subtitle, w=1080, h=720, fps=30.0, sec=1.6):
    import cv2
    raw_tmp = Path(out_mp4).with_suffix(".raw.mp4")
    writer = cv2.VideoWriter(str(raw_tmp), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    frame = np.full((h, w, 3), (20, 24, 34), dtype=np.uint8)
    (tw, _), _ = cv2.getTextSize(title, cv2.FONT_HERSHEY_SIMPLEX, 1.35, 3)
    cv2.putText(frame, title, ((w - tw) // 2, h // 2 - 14), cv2.FONT_HERSHEY_SIMPLEX, 1.35, (245, 248, 255), 3, cv2.LINE_AA)
    (sw, _), _ = cv2.getTextSize(subtitle, cv2.FONT_HERSHEY_SIMPLEX, 0.72, 2)
    cv2.putText(frame, subtitle, ((w - sw) // 2, h // 2 + 38), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (160, 185, 220), 2, cv2.LINE_AA)
    for _ in range(int(round(fps * sec))):
        writer.write(frame)
    writer.release()
    subprocess.run([
        "ffmpeg", "-y", "-i", str(raw_tmp),
        "-c:v", "libx264", "-preset", "fast", "-crf", "22", "-pix_fmt", "yuv420p",
        str(out_mp4),
    ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    raw_tmp.unlink(missing_ok=True)


def build_demo_video(ckpt_path=DEFAULT_CKPT, out_mp4=ROOT / "outputs" / "demo_final.mp4",
                     blur_bg=True, blur_face=False):
    """Build 1-3 min E-class demo video from unseen direct-filmed test videos:
    all 3 classes (front + oblique) + honest failure scenes, no model explanation."""
    import cv2

    eval_csv = TEST_EVAL_DIR / "test_predictions_clip.csv"
    if not eval_csv.exists():
        eval_test(final_ckpt=ckpt_path)
    with open(eval_csv, encoding="utf-8") as f:
        clips = {c["filename"]: c for c in csv.DictReader(f)}

    sections = [
        ("Class: Clap (Play / Pause)", "Unseen Seated Webcam Test — Front & Oblique 35 deg (9/9 PASS)", [
            "test_clap_01_front.mp4", "test_clap_02_front.mp4",
            "test_clap_06_oblique.mp4", "test_clap_08_oblique.mp4",
        ], "Clap"),
        ("Class: Swipe-Left (Previous)", "Unseen Webcam Test — Front, Oblique 35 deg & 55 deg (7/7 PASS)", [
            "test_sl_01_front.mp4", "test_sl_03_front.mp4",
            "test_sl_04_oblique.mp4", "test_sl_07_hard_oblique.mp4",
        ], "Swipe-Left"),
        ("Class: Swipe-Right (Next)", "Unseen Webcam Test — Right-Hand Generalization (Front & Oblique)", [
            "test_sr_02_front.mp4", "test_sr_04_front.mp4",
            "test_sr_06_oblique.mp4", "test_sr_07_oblique.mp4",
        ], "Swipe-Right"),
        ("Failure Cases (3 / 24 Clips)", "Return-Stroke Reversal & 55 deg Cross-Body Self-Occlusion", [
            "test_sr_01_front.mp4", "test_sr_05_oblique.mp4", "test_sr_08_hard_oblique.mp4",
        ], "FAIL CASE"),
    ]

    tmp_dir = Path(out_mp4).parent / "_demo_parts"
    shot_dir = Path(out_mp4).parent / "demo_screenshots"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    shot_dir.mkdir(parents=True, exist_ok=True)
    parts = []

    intro = tmp_dir / "00_intro.mp4"
    _make_title_card(intro, "motion-cognition inference for touchless media",
                     "Unseen Direct-Filmed Test Demo (Clap / Swipe-Left / Swipe-Right)", sec=2.2)
    parts.append(intro)

    idx = 1
    shot_targets = {
        "test_clap_01_front.mp4", "test_clap_06_oblique.mp4",
        "test_sl_04_oblique.mp4", "test_sl_07_hard_oblique.mp4",
        "test_sr_04_front.mp4", "test_sr_06_oblique.mp4",
        "test_sr_01_front.mp4", "test_sr_08_hard_oblique.mp4",
    }
    for title, subtitle, fnames, tag_prefix in sections:
        card = tmp_dir / f"{idx:02d}_card.mp4"
        _make_title_card(card, title, subtitle, sec=1.7)
        parts.append(card)
        idx += 1
        for fn in fnames:
            c = clips[fn]
            part_mp4 = tmp_dir / f"{idx:02d}_{Path(fn).stem}.mp4"
            vpath = ROOT / "data" / "test_videos" / c["class"] / fn
            npath = ROOT / c["npz_relpath"]
            render_overlay_clip(npath, vpath, ckpt_path, part_mp4, gt_class=c["class"],
                                view_label=f"{tag_prefix} | {c['view_angle']}",
                                blur_bg=blur_bg, blur_face=blur_face)
            parts.append(part_mp4)
            if fn in shot_targets:
                cap = cv2.VideoCapture(str(part_mp4))
                n_f = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                # For test_clap_01, also capture near end (3.2s) where Clap 80% triggers
                pos = int(n_f * 0.50)
                cap.set(cv2.CAP_PROP_POS_FRAMES, pos)
                ok, fr = cap.read()
                if ok:
                    cv2.imwrite(str(shot_dir / f"{Path(fn).stem}_mid.png"), fr)
                if fn == "test_clap_01_front.mp4":
                    cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, n_f - 15))
                    ok2, fr2 = cap.read()
                    if ok2:
                        cv2.imwrite(str(shot_dir / f"{Path(fn).stem}_end_clap80.png"), fr2)
                cap.release()
            idx += 1

    concat_txt = tmp_dir / "concat.txt"
    concat_txt.write_text("\n".join(f"file '{p.resolve()}'" for p in parts) + "\n", encoding="utf-8")
    out_mp4 = Path(out_mp4)
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run([
        "ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", str(concat_txt),
        "-c:v", "libx264", "-preset", "fast", "-crf", "22", "-pix_fmt", "yuv420p",
        "-movflags", "+faststart", str(out_mp4),
    ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    dur = subprocess.check_output([
        "ffprobe", "-v", "error", "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1", str(out_mp4),
    ], text=True).strip()
    print(f"Compiled demo MP4: {out_mp4} ({float(dur):.1f}s, {len(parts)} segments, blur_bg={blur_bg}, blur_face={blur_face})")
    return out_mp4, float(dur)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", help="keypoint .npz from p1_create_raw_keypoints.py")
    ap.add_argument("--video", help="optional source .mp4 to render OpenCV overlay")
    ap.add_argument("--out", help="output .mp4 path for overlay or --build-demo")
    ap.add_argument("--gt", default=None, help="optional ground-truth class name for overlay HUD")
    ap.add_argument("--ckpt", default=str(DEFAULT_CKPT))
    ap.add_argument("--no-viser", action="store_true", help="print predictions only")
    ap.add_argument("--blur-bg", action="store_true", help="apply MediaPipe segmentation background blur")
    ap.add_argument("--blur-face", action="store_true", help="apply automatic face oval blur")
    ap.add_argument("--eval-test", action="store_true", help="evaluate Baseline vs Final Model once on 24 test clips")
    ap.add_argument("--build-demo", action="store_true", help="compile 1-3 min unseen test demo MP4")
    args = ap.parse_args()

    if args.eval_test:
        eval_test(final_ckpt=args.ckpt)
        return

    if args.build_demo:
        out_p = Path(args.out) if args.out else ROOT / "outputs" / "demo_final.mp4"
        build_demo_video(ckpt_path=Path(args.ckpt), out_mp4=out_p,
                         blur_bg=args.blur_bg, blur_face=args.blur_face)
        return

    if not args.input:
        ap.error("--input is required unless --eval-test or --build-demo is specified.")

    if args.video:
        out_p = Path(args.out) if args.out else ROOT / "outputs" / f"overlay_{Path(args.input).stem}.mp4"
        gt = args.gt or Path(args.input).parent.name
        pred, conf, ok = render_overlay_clip(Path(args.input), Path(args.video), Path(args.ckpt), out_p,
                                             gt_class=gt, blur_bg=args.blur_bg, blur_face=args.blur_face)
        print(f"Saved overlay: {out_p} | GT={gt} | Pred={pred} ({conf*100:.1f}%) | Match={ok}")
        return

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
