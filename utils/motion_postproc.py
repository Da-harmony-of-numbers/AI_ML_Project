import numpy as np
import pandas as pd
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter1d
from scipy.signal import savgol_filter

FOOT_LANDMARKS = [27, 28, 29, 30, 31, 32]

LIMB_CHAINS = [
    # 좌측 다리 및 발
    (23, 25), (25, 27), (27, 29), (27, 31),
    # 우측 다리 및 발
    (24, 26), (26, 28), (28, 30), (28, 32),
    # 좌측 팔 및 손
    (11, 13), (13, 15), (15, 17), (15, 19), (15, 21),
    # 우측 팔 및 손
    (12, 14), (14, 16), (16, 18), (16, 20), (16, 22),
]


def load_raw_keypoints_with_vis(npz_path):
    """BlazePose 원본 시퀀스 (T, 33, 3) 및 visibility (T, 33) 로드."""
    data = np.load(npz_path, allow_pickle=True)["data"]
    df = pd.DataFrame(data, columns=["frame", "landmark", "x", "y", "z", "visibility"])
    pts_seq, vis_seq = [], []
    for _, group in df.groupby("frame"):
        group = group.sort_values("landmark")
        pts_seq.append(group[["x", "y", "z"]].values.astype(np.float64))
        vis_seq.append(group["visibility"].values.astype(np.float64))
    return np.array(pts_seq), np.array(vis_seq)


# 1단계: 저가시성 및 급격한 속도 스파이크 구간 PCHIP 보간
def interpolate_low_vis_and_outliers(raw_seq, vis_seq, fps=30.0, vis_thresh=0.35, spike_vel_thresh=9.5):
    seq = raw_seq.copy()
    T, J, _ = seq.shape
    if T < 6:
        return seq

    t_all = np.arange(T, dtype=np.float64)

    for j in range(J):
        bad = vis_seq[:, j] < vis_thresh

        # 단일 프레임 V자형 급격한 튐(spike) 검출
        step_prev = np.zeros(T)
        step_next = np.zeros(T)
        step_bridge = np.zeros(T)
        step_prev[1:] = np.linalg.norm(seq[1:, j] - seq[:-1, j], axis=-1) * fps
        step_next[:-1] = np.linalg.norm(seq[1:, j] - seq[:-1, j], axis=-1) * fps
        step_bridge[1:-1] = np.linalg.norm(seq[2:, j] - seq[:-2, j], axis=-1) * fps

        v_spike = (
            (step_prev > spike_vel_thresh)
            & (step_next > spike_vel_thresh)
            & (step_bridge < 0.65 * (step_prev + step_next))
        )
        bad = bad | v_spike

        valid_idx = np.where(~bad)[0]
        if len(valid_idx) < max(4, int(0.25 * T)) or len(valid_idx) == T:
            continue

        for c in range(3):
            y_valid = seq[valid_idx, j, c]
            interp_fn = PchipInterpolator(valid_idx.astype(np.float64), y_valid, extrapolate=False)
            filled = interp_fn(t_all)
            first_v, last_v = valid_idx[0], valid_idx[-1]
            if first_v > 0:
                filled[:first_v] = y_valid[0]
            if last_v < T - 1:
                filled[last_v + 1:] = y_valid[-1]
            seq[:, j, c] = filled

    return seq


# 2단계: 6개 발 관절(발목, 뒤꿈치, 발끝) 기반 평활화 지면 정렬
def align_smoothed_multifoot_ground(seq, fps=30.0, smooth_sec=0.14):
    out = seq.copy()
    raw_ground_y = np.min(out[:, FOOT_LANDMARKS, 1], axis=1)
    sigma = max(1.5, smooth_sec * fps)
    smooth_ground_y = gaussian_filter1d(raw_ground_y, sigma=sigma, mode="nearest")
    out[:, :, 1] -= smooth_ground_y[:, None]
    return out


# 3단계: FPS 비례 Savitzky-Golay 다항식 스무딩
def apply_savgol_temporal_smoothing(seq, fps=30.0, window_sec=0.22, polyorder=3):
    out = seq.copy()
    T = len(out)
    win = int(round(window_sec * fps))
    if win % 2 == 0:
        win += 1
    win = max(5, min(win, T if T % 2 == 1 else T - 1))
    if win <= polyorder or T < 5:
        return out
    return savgol_filter(out, window_length=win, polyorder=polyorder, axis=0, mode="interp")


# 4단계: 영상 내 중앙값 사지 길이 정방향 재투영 및 수직 지면 보정
def enforce_kinematic_bone_lengths(seq, vis_seq=None, vis_conf=0.65):
    out = seq.copy()
    T = len(out)

    canonical_len = {}
    for p_idx, c_idx in LIMB_CHAINS:
        vecs = seq[:, c_idx] - seq[:, p_idx]
        dists = np.linalg.norm(vecs, axis=-1)
        if vis_seq is not None:
            good = (vis_seq[:, p_idx] >= vis_conf) & (vis_seq[:, c_idx] >= vis_conf) & (dists > 1e-4)
            if good.sum() >= max(5, int(0.15 * T)):
                canonical_len[(p_idx, c_idx)] = float(np.median(dists[good]))
                continue
        canonical_len[(p_idx, c_idx)] = float(np.median(dists))

    for p_idx, c_idx in LIMB_CHAINS:
        target_l = canonical_len[(p_idx, c_idx)]
        raw_dir = seq[:, c_idx] - seq[:, p_idx]
        norms = np.linalg.norm(raw_dir, axis=-1, keepdims=True)
        unit_dir = raw_dir / np.maximum(norms, 1e-8)
        out[:, c_idx] = out[:, p_idx] + unit_dir * target_l

    min_y = out[:, :, 1].min(axis=1)
    lift = np.maximum(0.0, -min_y)
    out[:, :, 1] += lift[:, None]
    return out


def create_enhanced_target(raw_seq, vis_seq=None, fps=30.0, steps=("interp", "ground", "savgol", "bone")):
    """단계 조합 선택이 가능한 4단계 후처리 함수."""
    seq = raw_seq.copy()
    if vis_seq is None:
        vis_seq = np.ones((len(seq), seq.shape[1]), dtype=np.float64)

    if "interp" in steps:
        seq = interpolate_low_vis_and_outliers(seq, vis_seq, fps=fps)
    if "ground" in steps:
        seq = align_smoothed_multifoot_ground(seq, fps=fps)
    if "savgol" in steps:
        seq = apply_savgol_temporal_smoothing(seq, fps=fps)
    if "bone" in steps:
        seq = enforce_kinematic_bone_lengths(seq, vis_seq=vis_seq)
    else:
        min_y = seq[:, :, 1].min(axis=1)
        seq[:, :, 1] += np.maximum(0.0, -min_y)[:, None]
    return seq
