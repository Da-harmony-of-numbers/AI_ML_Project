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

TARGET_PER_CLASS = 10
MAX_PER_CHANNEL = 2

TOPUP_QUERIES = {
    "Sit-to-Stand": [
        "chair sit to stand exercise",
        "sit to stand physical therapy",
        "30 second sit to stand test",
        "의자 앉았다 일어나기 운동",
        "스쿼트 의자 앉았다 일어나기",
        "elderly sit to stand exercise",
        "chair stand workout",
    ],
    "Pick-Up": [
        "how to pick up something from the floor",
        "proper lifting technique off the floor",
        "golfer lift pick up object",
        "바닥 물건 줍기 자세",
        "허리 안 아프게 물건 들기",
        "pick up object off floor physical therapy",
        "bending down to pick up object",
    ],
    "Hand-Wave": [
        "포토월 손인사",
        "VIP시사회 포토월 손인사",
        "언론시사회 손인사",
        "시상식 레드카펫 손인사",
        "출국길 손인사",
        "패션쇼 포토월 손인사",
        "포토콜 손인사",
        "브랜드 포토콜 손인사",
        "행사 포토월 손인사",
        "미소 지으며 손인사",
    ],
}

BAD_KEYWORDS = [
    "kids", "song", "baby", "babies", "toddler", "cartoon", "nursery",
    "animation", "3d", "cgi", "roblox", "minecraft", "gacha", "meme",
    "cat", "dog", "envato", "shutterstock", "vecteezy", "pond5",
    "greenscreen", "green screen", "asmr", "mukbang", "고양이", "강아지",
    "동요", "아기", "키즈", "애니", "게임",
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

    sample_indices = set(np.linspace(int(total_frames * 0.08), int(total_frames * 0.92), 12).astype(int).tolist())
    det_cnt = 0
    vis_upper, vis_lower = [], []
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
                vis_upper.append(np.mean([lms[i].visibility for i in [11, 12, 13, 14, 15, 16, 23, 24]]))
                vis_lower.append(np.mean([lms[i].visibility for i in [25, 26, 27, 28, 31, 32]]))
        idx += 1
    cap.release()

    det_rate = det_cnt / max(1, len(sample_indices))
    mean_u = float(np.mean(vis_upper)) if vis_upper else 0.0
    mean_l = float(np.mean(vis_lower)) if vis_lower else 0.0

    if det_rate < 0.75:
        return False, {}
    if cls_name in ("Sit-to-Stand", "Pick-Up"):
        if mean_u < 0.58 or mean_l < 0.42:
            return False, {}
    else:
        if mean_u < 0.65 or mean_l < 0.15:
            return False, {}

    return True, {
        "fps": round(float(fps), 2),
        "frames": idx,
        "duration_s": round(idx / max(fps, 1.0), 2),
        "res": f"{w}x{h}",
        "screen_det_rate": round(det_rate, 3),
        "upper_vis": round(mean_u, 3),
        "lower_vis": round(mean_l, 3),
    }


def download_and_normalize(vid: str, cls_name: str, seq_num: int):
    yt = None
    for cl in ("ANDROID_VR", "ANDROID"):
        try:
            yt = YouTube(f"https://www.youtube.com/watch?v={vid}", client=cl)
            _ = yt.title
            break
        except Exception:
            yt = None
    if yt is None:
        return None, "yt_fail"

    title = yt.title or ""
    tl = title.lower()
    if any(b in tl for b in BAD_KEYWORDS):
        return None, "bad_kw"
    length = yt.length or 0
    if length < 4 or length > 140:
        return None, f"len={length}"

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

    clean_name = f"{cls_name.lower().replace('-', '')}_{seq_num:02d}_{vid}.mp4"
    out_mp4 = RAW_VIDEO_DIR / cls_name / clean_name
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    # Trim to 20s from start (or skip first 3s if longer than 30s)
    ss = "3" if length > 35 else "0"
    cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-ss", ss, "-i", str(raw_tmp),
        "-t", "20",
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
    fig, axes = plt.subplots(rows, cols, figsize=(15, 2.65 * rows))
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
            f"det={float(rec['screen_det_rate']):.2f} u={float(rec['upper_vis']):.2f} l={float(rec['lower_vis']):.2f}",
            fontsize=7.3,
        )
    plt.tight_layout()
    fig.savefig(PREVIEW_PNG, dpi=130)
    plt.close(fig)
    print("Saved contact sheet:", PREVIEW_PNG)


def main():
    pose_model = init_pose()

    # Load existing records
    existing = []
    if MANIFEST_CSV.exists():
        with open(MANIFEST_CSV, encoding="utf-8") as f:
            existing = list(csv.DictReader(f))

    by_cls = {"Sit-to-Stand": [], "Pick-Up": [], "Hand-Wave": []}
    for r in existing:
        if (RAW_VIDEO_DIR / r["class"] / r["filename"]).exists():
            by_cls[r["class"]].append(r)

    # Recover locally cached 9FwV5CKn9-Y for Sit-to-Stand if present
    cached_9fw = TMP_DIR / "Sit-to-Stand_9FwV5CKn9-Y_raw.mp4"
    if cached_9fw.exists() and not any(r["video_id"] == "9FwV5CKn9-Y" for r in by_cls["Sit-to-Stand"]):
        seq_num = len(by_cls["Sit-to-Stand"]) + 1
        fn = f"sittostand_{seq_num:02d}_9FwV5CKn9-Y.mp4"
        out_mp4 = RAW_VIDEO_DIR / "Sit-to-Stand" / fn
        subprocess.run([
            "ffmpeg", "-y", "-loglevel", "error", "-i", str(cached_9fw),
            "-t", "20", "-vf", "scale=-2:'min(720,ih)'",
            "-c:v", "libx264", "-preset", "fast", "-crf", "23", "-pix_fmt", "yuv420p", "-an", str(out_mp4)
        ], check=False)
        ok, qinfo = screen_video_quality(out_mp4, "Sit-to-Stand", pose_model)
        if ok:
            meta = {
                "video_id": "9FwV5CKn9-Y", "class": "Sit-to-Stand", "filename": fn,
                "url": "https://www.youtube.com/watch?v=9FwV5CKn9-Y",
                "channel_id": "UC_BanffSportMedicine", "author": "Banff Sport Medicine",
                "title": "Chair sit to stand (Box Squat)", "group_id": "Sit-to-Stand_BanffSportMedicine",
            }
            meta.update(qinfo)
            by_cls["Sit-to-Stand"].append(meta)
            print("Recovered cached Sit-to-Stand 9FwV5CKn9-Y!")

    for cls_name in ["Sit-to-Stand", "Pick-Up", "Hand-Wave"]:
        cur = by_cls[cls_name]
        if len(cur) >= TARGET_PER_CLASS:
            continue
        print(f"\n========== Top-up {cls_name}: {len(cur)} -> {TARGET_PER_CLASS} ==========")
        seen_ids = {r["video_id"] for r in cur}
        ch_counts = {}
        for r in cur:
            ch = r.get("channel_id", "unknown")
            ch_counts[ch] = ch_counts.get(ch, 0) + 1

        cand_ids = []
        for q in TOPUP_QUERIES[cls_name]:
            try:
                for v in (Search(q).videos or [])[:12]:
                    if v.video_id and v.video_id not in seen_ids:
                        seen_ids.add(v.video_id)
                        cand_ids.append(v.video_id)
            except Exception as e:
                print(f"  Search warn ({q}): {e}")
        print(f"  New candidate pool: {len(cand_ids)}")

        for vid in cand_ids:
            if len(cur) >= TARGET_PER_CLASS:
                break
            seq_num = len(cur) + 1
            try:
                res, status = download_and_normalize(vid, cls_name, seq_num)
                if not res:
                    continue
                out_mp4, meta = res
                ch = meta["channel_id"]
                if ch != "unknown" and ch_counts.get(ch, 0) >= MAX_PER_CHANNEL:
                    out_mp4.unlink(missing_ok=True)
                    continue
                ok, qinfo = screen_video_quality(out_mp4, cls_name, pose_model)
                if not ok:
                    out_mp4.unlink(missing_ok=True)
                    print(f"  SKIP_POSE: {vid} ({meta['title'][:38]})")
                    continue
                ch_counts[ch] = ch_counts.get(ch, 0) + 1
                meta.update(qinfo)
                meta["group_id"] = f"{cls_name}_{ch}" if ch != "unknown" else f"{cls_name}_{vid}"
                cur.append(meta)
                print(
                    f"  [{len(cur):02d}/{TARGET_PER_CLASS}] OK {meta['filename']} | "
                    f"det={qinfo['screen_det_rate']} u={qinfo['upper_vis']} l={qinfo['lower_vis']} | "
                    f"{meta['author'][:20]}"
                )
            except Exception as e:
                print(f"  ERR {vid}: {str(e)[:60]}")

        print(f"  Final count for {cls_name}: {len(cur)}/{TARGET_PER_CLASS} (unique groups={len(set(r['group_id'] for r in cur))})")

    pose_model.close()

    all_records = by_cls["Sit-to-Stand"] + by_cls["Pick-Up"] + by_cls["Hand-Wave"]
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

    with open(MANIFEST_JSON, "w", encoding="utf-8") as f:
        json.dump(by_cls, f, indent=2, ensure_ascii=False)

    print(f"\nUpdated manifest: {MANIFEST_CSV} (total={len(all_records)} videos)")
    make_contact_sheet(all_records)


if __name__ == "__main__":
    main()
