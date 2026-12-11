"""Shared helpers for p1_2 / p2 / p3 / p4.

Coordinate convention (from p1_create_raw_keypoints.py):
MediaPipe pose_world_landmarks, metres, origin at the hip centre, y flipped so +y is up.
"""
import csv
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RAW_KEYPOINT_DIR = ROOT / "data" / "raw_keypoints"
PROCESSED_DIR = ROOT / "data" / "processed"
DATASET_DIR = ROOT / "data" / "dataset"
MANIFEST_CSV = ROOT / "data" / "manifests" / "video_manifest.csv"

SEQ_LENGTH = 30
STRIDE = 15
TARGET_HZ = 30.0

# BlazePose left/right landmark pairs, used for mirroring.
_FLIP_PAIRS = [(1, 4), (2, 5), (3, 6), (7, 8), (9, 10), (11, 12), (13, 14), (15, 16),
               (17, 18), (19, 20), (21, 22), (23, 24), (25, 26), (27, 28), (29, 30), (31, 32)]
FLIP_INDEX = np.arange(33)
for _a, _b in _FLIP_PAIRS:
    FLIP_INDEX[_a], FLIP_INDEX[_b] = _b, _a

L_SH, R_SH, L_EL, R_EL, L_WR, R_WR = 11, 12, 13, 14, 15, 16
L_HIP, R_HIP, L_KN, R_KN, L_AN, R_AN = 23, 24, 25, 26, 27, 28
# 12 upper-body landmarks (shoulders, elbows, wrists, pinky, index, thumb):
# immune to off-screen lower-body hallucination on chest-up webcam clips.
UPPER_IDX = np.arange(11, 23)


# ---------------------------------------------------------------- loading
def class_names():
    """Label order = class folder names sorted alphabetically (Clap=0, Swipe-Left=1, Swipe-Right=2)."""
    return sorted(p.name for p in RAW_KEYPOINT_DIR.iterdir() if p.is_dir())


def load_manifest():
    with open(MANIFEST_CSV, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def load_keypoints(npz_path):
    """Return detected frames only: pts (T,33,3), vis (T,33), t_sec (T,), fps."""
    z = np.load(npz_path, allow_pickle=True)
    data = np.asarray(z["data"], dtype=np.float64)
    frames = np.unique(data[:, 0]).astype(int)
    order = np.lexsort((data[:, 1], data[:, 0]))
    data = data[order].reshape(len(frames), 33, 6)
    pts, vis = data[:, :, 2:5], data[:, :, 5]
    fps = float(z["fps"]) if "fps" in z.files else 30.0
    if "pts_sec" in z.files and len(z["pts_sec"]) > frames.max():
        t_sec = np.asarray(z["pts_sec"], dtype=np.float64)[frames]
    else:
        t_sec = frames / fps
    return pts, vis, t_sec, fps


# ---------------------------------------------------------------- time axis
def resample_uniform(pts, vis, t_sec, hz=TARGET_HZ):
    """Linear interpolation onto a uniform `hz` grid using the decoded frame timestamps (PTS).
    Undetected frames are bridged by the same interpolation."""
    grid = np.arange(t_sec[0], t_sec[-1] + 1e-9, 1.0 / hz)
    T, J, C = pts.shape
    flat = pts.reshape(T, J * C)
    out = np.stack([np.interp(grid, t_sec, flat[:, k]) for k in range(J * C)], axis=1)
    vis_out = np.stack([np.interp(grid, t_sec, vis[:, j]) for j in range(J)], axis=1)
    return out.reshape(len(grid), J, C), vis_out


def window_starts(T, seq_length=SEQ_LENGTH, stride=STRIDE):
    return list(range(0, T - seq_length + 1, stride))


def mirror(seq):
    """Left-right mirror of (..., 33, 3): swap left/right landmarks and negate x."""
    out = seq[..., FLIP_INDEX, :].copy()
    out[..., 0] *= -1.0
    return out


def mirror_labels(y, labels):
    """Swap directional class labels under horizontal mirroring (Swipe-Left <-> Swipe-Right, Clap unchanged)."""
    out = np.asarray(y, dtype=np.int64).copy()
    if "Swipe-Left" in labels and "Swipe-Right" in labels:
        sl, sr = labels["Swipe-Left"], labels["Swipe-Right"]
        m_sl, m_sr = (out == sl), (out == sr)
        out[m_sl] = sr
        out[m_sr] = sl
    return out


# ---------------------------------------------------------------- features
def _angle(a, b, c):
    """Angle at b (radians) for (..., 3) points."""
    v1, v2 = a - b, c - b
    cos = (v1 * v2).sum(-1) / (np.linalg.norm(v1, axis=-1) * np.linalg.norm(v2, axis=-1) + 1e-8)
    return np.arccos(np.clip(cos, -1.0, 1.0))


def feat_xyz(w):
    """Baseline input: raw coordinates, (N, L, 33, 3) -> (N, L, 99)."""
    return w.reshape(w.shape[0], w.shape[1], -1)


def _canonicalize(w):
    """Body-size and viewpoint normalisation per window.
    - translate so the mean hip centre of the window is the origin
    - divide by the mean torso length (shoulder centre to hip centre)
    - rotate about the vertical (y) axis so the mean hip line points along +x"""
    hip_c = (w[:, :, L_HIP] + w[:, :, R_HIP]) / 2
    sh_c = (w[:, :, L_SH] + w[:, :, R_SH]) / 2
    out = w - hip_c.mean(axis=1)[:, None, None, :]
    torso = np.linalg.norm(sh_c - hip_c, axis=-1).mean(axis=1)
    out = out / (torso[:, None, None, None] + 1e-6)
    hip_vec = (w[:, :, R_HIP] - w[:, :, L_HIP]).mean(axis=1)
    yaw = np.arctan2(hip_vec[:, 2], hip_vec[:, 0])
    c, s = np.cos(yaw), np.sin(yaw)
    x, z = out[..., 0], out[..., 2]
    out = out.copy()
    out[..., 0] = c[:, None, None] * x + s[:, None, None] * z
    out[..., 2] = -s[:, None, None] * x + c[:, None, None] * z
    return out


def feat_canon(w):
    """Coordinates after body-size + viewpoint normalisation, (N, L, 99)."""
    c = _canonicalize(w)
    return c.reshape(c.shape[0], c.shape[1], -1)


def feat_kin(w):
    """View-invariant kinematic channels + their per-frame change, (N, L, 2*K)."""
    c = _canonicalize(w)
    y = c[..., 1]
    ch = [
        _angle(c[:, :, L_HIP], c[:, :, L_KN], c[:, :, L_AN]),   # knee flexion
        _angle(c[:, :, R_HIP], c[:, :, R_KN], c[:, :, R_AN]),
        _angle(c[:, :, L_SH], c[:, :, L_HIP], c[:, :, L_KN]),   # hip flexion
        _angle(c[:, :, R_SH], c[:, :, R_HIP], c[:, :, R_KN]),
        _angle(c[:, :, L_SH], c[:, :, L_EL], c[:, :, L_WR]),    # elbow
        _angle(c[:, :, R_SH], c[:, :, R_EL], c[:, :, R_WR]),
        _angle(c[:, :, L_HIP], c[:, :, L_SH], c[:, :, L_EL]),   # shoulder elevation
        _angle(c[:, :, R_HIP], c[:, :, R_SH], c[:, :, R_EL]),
    ]
    sh_c = (c[:, :, L_SH] + c[:, :, R_SH]) / 2
    hip_c = (c[:, :, L_HIP] + c[:, :, R_HIP]) / 2
    trunk = sh_c - hip_c
    ch.append(np.arccos(np.clip(trunk[..., 1] / (np.linalg.norm(trunk, axis=-1) + 1e-8), -1, 1)))  # trunk lean
    foot_y = np.minimum(y[:, :, L_AN], y[:, :, R_AN])
    ch += [
        y[:, :, L_WR] - y[:, :, L_SH], y[:, :, R_WR] - y[:, :, R_SH],   # wrist height vs shoulder
        y[:, :, L_WR] - foot_y, y[:, :, R_WR] - foot_y,                 # wrist height above feet
        hip_c[..., 1] - foot_y,                                         # hip height above feet
        c[:, :, L_WR, 0] - c[:, :, L_SH, 0], c[:, :, R_WR, 0] - c[:, :, R_SH, 0],  # lateral wrist offset
    ]
    f = np.stack(ch, axis=-1)
    vel = np.diff(f, axis=1, prepend=f[:, :1])
    return np.concatenate([f, vel], axis=-1)


def _canonicalize_upper(w):
    """Upper-body shoulder-frame normalisation per window (no lower-body / hip dependence).
    - keep 12 upper-body landmarks (11..22: shoulders, elbows, wrists, hands)
    - translate so the mean shoulder centre of the window is the origin
    - divide by the mean shoulder width ||L_SH - R_SH||
    - rotate about the vertical (+y) axis so the mean shoulder vector (L_SH - R_SH) points along +x"""
    sh_c = (w[:, :, L_SH] + w[:, :, R_SH]) / 2.0
    sh_vec_seq = w[:, :, L_SH] - w[:, :, R_SH]
    sh_w = np.linalg.norm(sh_vec_seq, axis=-1).mean(axis=1)
    upper = w[:, :, UPPER_IDX, :] - sh_c.mean(axis=1)[:, None, None, :]
    upper = upper / (sh_w[:, None, None, None] + 1e-6)
    sh_vec = sh_vec_seq.mean(axis=1)
    yaw = np.arctan2(sh_vec[:, 2], sh_vec[:, 0])
    c, s = np.cos(yaw), np.sin(yaw)
    x, z = upper[..., 0], upper[..., 2]
    out = upper.copy()
    out[..., 0] = c[:, None, None] * x + s[:, None, None] * z
    out[..., 2] = -s[:, None, None] * x + c[:, None, None] * z
    return out


def feat_upper_norm(w):
    """Shoulder-centred, shoulder-width scaled, yaw-aligned upper-body 3D coordinates, (N, L, 36)."""
    u = _canonicalize_upper(w)
    return u.reshape(u.shape[0], u.shape[1], -1)


def feat_upper_vel(w):
    """Upper-body shoulder-frame coordinates + 1st-order frame-to-frame velocity Δp, (N, L, 72)."""
    pos = feat_upper_norm(w)
    vel = np.diff(pos, axis=1, prepend=pos[:, :1])
    return np.concatenate([pos, vel], axis=-1)


def feat_upper_vel_pair(w):
    """upper_vel (72ch) + 6 vertical-height-invariant bimanual wrist interaction channels -> (N, L, 78):
    - 3D relative vector (L_WR - R_WR) [3ch]
    - Euclidean inter-wrist distance ||L_WR - R_WR|| [1ch]
    - 1st-order inter-wrist distance velocity Δd [1ch]
    - Symmetric horizontal velocity product (ΔL_WR.x * -ΔR_WR.x) [1ch]"""
    u = _canonicalize_upper(w)  # (N, L, 12, 3); idx 4 = L_WR (15), idx 5 = R_WR (16)
    pos = u.reshape(u.shape[0], u.shape[1], -1)
    vel = np.diff(pos, axis=1, prepend=pos[:, :1])
    lwr, rwr = u[:, :, 4, :], u[:, :, 5, :]
    rel = lwr - rwr
    dist = np.linalg.norm(rel, axis=-1, keepdims=True)
    d_vel = np.diff(dist, axis=1, prepend=dist[:, :1])
    dlx = np.diff(lwr[..., 0:1], axis=1, prepend=lwr[:, :1, 0:1])
    drx = np.diff(rwr[..., 0:1], axis=1, prepend=rwr[:, :1, 0:1])
    sym_vx = dlx * (-drx)
    return np.concatenate([pos, vel, rel, dist, d_vel, sym_vx], axis=-1)


FEATURES = {
    "xyz": feat_xyz,
    "canon": feat_canon,
    "kin": feat_kin,
    "upper_norm": feat_upper_norm,
    "upper_vel": feat_upper_vel,
    "upper_vel_pair": feat_upper_vel_pair,
}


def make_features(name, windows):
    return FEATURES[name](np.asarray(windows, dtype=np.float64)).astype(np.float32)
