import os
import csv
import json
import subprocess
from pathlib import Path

import cv2
import numpy as np
import mediapipe as mp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pytubefix import YouTube, Search

ROOT = Path(__file__).resolve().parent.parent
RAW_VIDEO_DIR = ROOT / "data" / "raw_videos"
TMP_DIR = ROOT / "outputs" / "_tmp_dl"
MANIFEST_CSV = ROOT / "data" / "manifests" / "video_manifest.csv"
MANIFEST_JSON = ROOT / "data" / "manifests" / "video_manifest.json"
PREVIEW_PNG = ROOT / "outputs" / "dataset_preview_30.png"

TMP_DIR.mkdir(parents=True, exist_ok=True)
MANIFEST_CSV.parent.mkdir(parents=True, exist_ok=True)

TARGET_PER_CLASS = 10
MAX_PER_CHANNEL = 2

SEED_IDS = {
    "Sit-to-Stand": ["t9VcbcNEW4E", "9FwV5CKn9-Y", "lkcABFWXjjo", "ITv-_BkcrD0"],
    "Pick-Up": ["N2fS83qF4lA", "aUBdzlK9flE", "CmnQSipNMXQ", "4rc1aya3yW0"],
    "Hand-Wave": ["tg6DkqMkNio"],
}

SEARCH_QUERIES = {
    "Sit-to-Stand": [
        "sit to stand exercise #shorts",
        "chair sit to stand physical therapy #shorts",
        "chair stand exercise #shorts",
        "sit to stand test #shorts",
        "의자 앉았다 일어나기 운동 #shorts",
        "의자 스쿼트 일어나기 #shorts",
        "sit to stand seniors exercise #shorts",
    ],
    "Pick-Up": [
        "how to pick up object from floor #shorts",
        "golfer's lift physical therapy #shorts",
        "proper way to pick up from floor back pain #shorts",
        "lift box from floor posture #shorts",
        "바닥 물건 줍기 허리 자세 #shorts",
        "물건 들기 허리 안 아프게 #shorts",
        "pick up something off floor back pain #shorts",
    ],
    "Hand-Wave": [
        "손인사 #shorts",
        "출근길 손인사 #shorts",
        "퇴근길 손인사 #shorts",
        "공항 손인사 전신 #shorts",
        "포토타임 손인사 #shorts",
        "무대인사 손인사 #shorts",
        "해맑게 손인사 #shorts",
        "카메라 향해 손인사 #shorts",
    ],
}

BAD_KEYWORDS = [
    "kids", "song", "baby", "babies", "toddler", "cartoon", "nursery",
    "animation", "3d", "cgi", "roblox", "minecraft", "gacha", "meme",
    "cat", "dog", "envato", "shutterstock", "vecteezy", "pond5",
    "greenscreen", "green screen", "ai generated", "asmr", "mukbang",
]


def init_pose():
    return mp.solutions.pose.Pose(
        static_image_mode=True,
        model_complexity=1,
        enable_segmentation=False,
        min_detection_confidence=0.5,
    )


def screen_video_quality(video_path: Path, cls_name: str, pose_model):
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return False, {}
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if total_frames < 60:
        cap.release()
        return False, {}

    # Sample 12 evenly spaced frames sequentially
    sample_indices = set(np.linspace(int(total_frames * 0.08), int(total_frames * 0.92), 12).astype(int).tolist())
    det_cnt = 0
    vis_upper = []
    vis_lower = []
    idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if idx in sample_indices:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            res = pose_model.process(rgb)
            if res.pose_landmarks and res.pose_world_landmarks:
                det_cnt += 1
                lms = res.pose_landmarks.landmark
                u_vis = np.mean([lms[i].visibility for i in [11, 12, 13, 14, 15, 16, 23, 24]])
                l_vis = np.mean([lms[i].visibility for i in [25, 26, 27, 28, 31, 32]])
                vis_upper.append(u_vis)
                vis_lower.append(l_vis)
        idx += 1
    cap.release()

    det_rate = det_cnt / max(1, len(sample_indices))
    mean_u = float(np.mean(vis_upper)) if vis_upper else 0.0
    mean_l = float(np.mean(vis_lower)) if vis_lower else 0.0

    if det_rate < 0.75:
        return False, {}
    if cls_name in ("Sit-to-Stand", "Pick-Up"):
        if mean_u < 0.60 or mean_l < 0.45:
            return False, {}
    else:
        # Hand-Wave: upper body + torso clearly visible; prefer hip/legs visible too
        if mean_u < 0.65 or mean_l < 0.25:
            return False, {}

    info = {
        "fps": round(float(fps), 2),
        "frames": idx,
        "duration_s": round(idx / max(fps, 1.0), 2),
        "res": f"{w}x{h}",
        "screen_det_rate": round(det_rate, 3),
        "upper_vis": round(mean_u, 3),
        "lower_vis": round(mean_l, 3),
    }
    return True, info


def download_and_normalize(vid: str, cls_name: str, seq_num: int):
    yt = YouTube(f"https://www.youtube.com/watch?v={vid}", client="ANDROID_VR")
    title = yt.title or ""
    tl = title.lower()
    if any(b in tl for b in BAD_KEYWORDS):
        return None, "bad_keyword"
    length = yt.length or 0
    if length < 4 or length > 75:
        return None, f"length={length}"

    # Prefer 720p/1080p H.264 (non-SABR) mp4 stream, fallback to progressive mp4
    mp4_streams = [s for s in yt.streams.filter(file_extension="mp4", only_video=True) if not getattr(s, "is_sabr", False)]
    mp4_streams.sort(key=lambda s: int((s.resolution or "0p").replace("p", "")), reverse=True)
    st = next((s for s in mp4_streams if int((s.resolution or "0p").replace("p", "")) <= 1080), None)
    if not st:
        st = yt.streams.filter(progressive=True, file_extension="mp4").order_by("resolution").desc().first()
    if not st:
        return None, "no_stream"

    raw_tmp = TMP_DIR / f"{cls_name}_{vid}_raw.mp4"
    if not raw_tmp.exists():
        st.download(output_path=str(TMP_DIR), filename=raw_tmp.name)

    # Transcode to clean H.264 MP4 (capped at 25s, max height 720p) so OpenCV/MediaPipe read 100% frames cleanly
    clean_name = f"{cls_name.lower().replace('-', '')}_{seq_num:02d}_{vid}.mp4"
    out_mp4 = RAW_VIDEO_DIR / cls_name / clean_name
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-i", str(raw_tmp),
        "-t", "25",
        "-vf", "scale=-2:'min(720,ih)'",
        "-c:v", "libx264", "-preset", "fast", "-crf", "23",
        "-pix_fmt", "yuv420p", "-an",
        str(out_mp4),
    ]
    subprocess.run(cmd, check=False)
    if not out_mp4.exists() or out_mp4.stat().st_size < 30000:
        if out_mp4.exists():
            out_mp4.unlink()
        return None, "ffmpeg_fail"

    meta = {
        "video_id": vid,
        "class": cls_name,
        "filename": clean_name,
        "url": f"https://www.youtube.com/watch?v={vid}",
        "channel_id": yt.channel_id or "unknown",
        "author": yt.author or "unknown",
        "title": title,
    }
    return (out_mp4, meta), "ok"


def make_contact_sheet(records):
    n = len(records)
    if n == 0:
        return
    cols = 5
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(15, 2.7 * rows))
    axes = np.array(axes).reshape(rows, cols)
    for idx in range(rows * cols):
        ax = axes[idx // cols, idx % cols]
        ax.axis("off")
        if idx >= n:
            continue
        rec = records[idx]
        vp = RAW_VIDEO_DIR / rec["class"] / rec["filename"]
        cap = cv2.VideoCapture(str(vp))
        frames = []
        while True:
            ret, f = cap.read()
            if not ret:
                break
            frames.append(f)
        cap.release()
        if frames:
            mid = frames[len(frames) // 2]
            ax.imshow(cv2.cvtColor(mid, cv2.COLOR_BGR2RGB))
        ax.set_title(
            f"[{rec['class']}] {rec['filename'][:18]}\n"
            f"det={rec['screen_det_rate']:.2f} u={rec['upper_vis']:.2f} l={rec['lower_vis']:.2f}",
            fontsize=7.5,
        )
    plt.tight_layout()
    fig.savefig(PREVIEW_PNG, dpi=130)
    plt.close(fig)
    print("Saved contact sheet:", PREVIEW_PNG)


def main():
    pose_model = init_pose()
    all_records = []

    for cls_name in ["Sit-to-Stand", "Pick-Up", "Hand-Wave"]:
        print(f"\n========== Collecting {cls_name} (target={TARGET_PER_CLASS}) ==========")
        # Build candidate ID list: seeds first, then Search results (v.video_id only for speed)
        cand_ids = list(SEED_IDS.get(cls_name, []))
        seen_ids = set(cand_ids)
        for q in SEARCH_QUERIES[cls_name]:
            try:
                res = Search(q).videos or []
                for v in res[:10]:
                    if v.video_id and v.video_id not in seen_ids:
                        seen_ids.add(v.video_id)
                        cand_ids.append(v.video_id)
            except Exception as e:
                print(f"  Search warn ({q}): {e}")
        print(f"  Candidate pool size: {len(cand_ids)}")

        cls_records = []
        ch_counts = {}
        for vid in cand_ids:
            if len(cls_records) >= TARGET_PER_CLASS:
                break
            seq_num = len(cls_records) + 1
            try:
                res, status = download_and_normalize(vid, cls_name, seq_num)
                if not res:
                    continue
                out_mp4, meta = res
                ch = meta["channel_id"]
                if ch != "unknown" and ch_counts.get(ch, 0) >= MAX_PER_CHANNEL:
                    out_mp4.unlink(missing_ok=True)
                    print(f"  SKIP_DUP_CH: {vid} ({meta['author']})")
                    continue

                ok, qinfo = screen_video_quality(out_mp4, cls_name, pose_model)
                if not ok:
                    out_mp4.unlink(missing_ok=True)
                    print(f"  SKIP_POSE: {vid} ({meta['title'][:40]})")
                    continue

                ch_counts[ch] = ch_counts.get(ch, 0) + 1
                meta.update(qinfo)
                meta["group_id"] = f"{cls_name}_{ch}" if ch != "unknown" else f"{cls_name}_{vid}"
                cls_records.append(meta)
                print(
                    f"  [{len(cls_records):02d}/{TARGET_PER_CLASS}] OK {meta['filename']} | "
                    f"det={qinfo['screen_det_rate']} u={qinfo['upper_vis']} l={qinfo['lower_vis']} | "
                    f"{meta['author'][:20]}"
                )
            except Exception as e:
                print(f"  ERR {vid}: {str(e)[:60]}")

        all_records.extend(cls_records)
        print(f"  Collected {len(cls_records)}/{TARGET_PER_CLASS} for {cls_name} (unique groups={len(set(r['group_id'] for r in cls_records))})")

    pose_model.close()

    # Save CSV + JSON manifests
    if all_records:
        fieldnames = [
            "class", "filename", "video_id", "group_id", "channel_id", "author",
            "fps", "frames", "duration_s", "res", "screen_det_rate", "upper_vis", "lower_vis",
            "url", "title",
        ]
        with open(MANIFEST_CSV, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for r in all_records:
                writer.writerow({k: r.get(k, "") for k in fieldnames})

        by_cls = {}
        for r in all_records:
            by_cls.setdefault(r["class"], []).append(r)
        with open(MANIFEST_JSON, "w", encoding="utf-8") as f:
            json.dump(by_cls, f, indent=2, ensure_ascii=False)

        print(f"\nSaved manifest: {MANIFEST_CSV} (total={len(all_records)} videos)")
        make_contact_sheet(all_records)


if __name__ == "__main__":
    main()
