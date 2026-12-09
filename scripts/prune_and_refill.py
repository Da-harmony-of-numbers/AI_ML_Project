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

DROP_IDS = {"ig80CxjAbBE", "Y0UDu2sD7Po", "IiGiPO_R_rU", "U6moyZYrXOY", "vvR9F_5oDEQ", "aKhAzvQfuow"}

QUERIES = {
    "Sit-to-Stand": [
        "sit to stand exercise tutorial",
        "chair stand exercise home",
        "의자에서 일어나기 운동",
        "chair squat senior exercise",
    ],
    "Pick-Up": [
        "hip hinge pick up off floor",
        "how to bend down and pick up object",
        "물건 줍기 허리 보호 자세",
        "pick up box from floor posture",
    ],
    "Hand-Wave": [
        "포토월 손인사",
        "공항 출국 손인사",
        "시사회 손인사",
        "포토콜 손인사",
        "팬들에게 손인사",
        "무대 손인사",
        "레드카펫 손인사",
        "출근길 손인사",
        "배우 포토월 손인사",
    ],
}

BAD = [
    "kids", "song", "baby", "cartoon", "3d", "dog", "cat", "envato",
    "shutterstock", "단체", "멤버", "전원", "그룹", "커플", "부부",
]


def screen(vp: Path, cls: str, pose):
    cap = cv2.VideoCapture(str(vp))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    nf = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if nf < 60:
        cap.release()
        return False, {}
    sidx = set(np.linspace(int(nf * 0.08), int(nf * 0.92), 10).astype(int).tolist())
    det, us, ls = 0, [], []
    i = 0
    while True:
        ret, fr = cap.read()
        if not ret:
            break
        if i in sidx:
            res = pose.process(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB))
            if res.pose_landmarks and res.pose_world_landmarks:
                det += 1
                lm = res.pose_landmarks.landmark
                us.append(np.mean([lm[k].visibility for k in [11, 12, 13, 14, 15, 16, 23, 24]]))
                ls.append(np.mean([lm[k].visibility for k in [25, 26, 27, 28, 31, 32]]))
        i += 1
    cap.release()
    dr = det / max(1, len(sidx))
    mu = float(np.mean(us)) if us else 0.0
    ml = float(np.mean(ls)) if ls else 0.0
    if dr < 0.75:
        return False, {}
    if cls in ("Sit-to-Stand", "Pick-Up") and (mu < 0.58 or ml < 0.42):
        return False, {}
    if cls == "Hand-Wave" and (mu < 0.65 or ml < 0.25):
        return False, {}
    return True, {
        "fps": round(float(fps), 2),
        "frames": i,
        "duration_s": round(i / max(fps, 1.0), 2),
        "res": f"{w}x{h}",
        "screen_det_rate": round(dr, 3),
        "upper_vis": round(mu, 3),
        "lower_vis": round(ml, 3),
    }


def main():
    with open(MANIFEST_CSV, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    by_cls = {"Sit-to-Stand": [], "Pick-Up": [], "Hand-Wave": []}
    for r in rows:
        fp = RAW_VIDEO_DIR / r["class"] / r["filename"]
        if r["video_id"] in DROP_IDS:
            fp.unlink(missing_ok=True)
            print("Pruned:", r["filename"])
            continue
        if fp.exists():
            by_cls[r["class"]].append(r)

    pose = mp.solutions.pose.Pose(static_image_mode=True, model_complexity=1, min_detection_confidence=0.5)
    TARGET = 10

    for cls in ["Sit-to-Stand", "Pick-Up", "Hand-Wave"]:
        cur = by_cls[cls]
        seen = {r["video_id"] for r in cur} | DROP_IDS
        ch_cnt = {}
        for r in cur:
            ch = r.get("channel_id", "unknown")
            ch_cnt[ch] = ch_cnt.get(ch, 0) + 1
        if len(cur) >= TARGET:
            continue
        print(f"\n=== Refill {cls}: {len(cur)} -> {TARGET} ===")
        cands = []
        for q in QUERIES[cls]:
            try:
                for v in (Search(q).videos or [])[:12]:
                    if v.video_id and v.video_id not in seen:
                        seen.add(v.video_id)
                        cands.append(v.video_id)
            except Exception:
                pass
        print(f"  Candidate IDs: {len(cands)}")
        cls_slug = cls.lower().replace("-", "")
        for vid in cands:
            if len(cur) >= TARGET:
                break
            try:
                yt = YouTube(f"https://www.youtube.com/watch?v={vid}", client="ANDROID_VR")
                title = yt.title or ""
                if any(b in title.lower() for b in BAD):
                    continue
                if not (4 <= (yt.length or 0) <= 140):
                    continue
                ch = yt.channel_id or "unknown"
                if ch != "unknown" and ch_cnt.get(ch, 0) >= 2:
                    continue
                st = yt.streams.filter(progressive=True, file_extension="mp4").order_by("resolution").desc().first()
                if not st:
                    continue
                raw_p = TMP_DIR / f"{cls}_{vid}_prog.mp4"
                if not raw_p.exists():
                    st.download(output_path=str(TMP_DIR), filename=raw_p.name)
                idx_num = len(cur) + 20
                fn = f"{cls_slug}_{idx_num:02d}_{vid}.mp4"
                out_p = RAW_VIDEO_DIR / cls / fn
                ss = "3" if (yt.length or 0) > 35 else "0"
                subprocess.run(
                    [
                        "ffmpeg", "-y", "-loglevel", "error", "-ss", ss, "-i", str(raw_p),
                        "-t", "20", "-c:v", "libx264", "-preset", "fast", "-crf", "23",
                        "-pix_fmt", "yuv420p", "-an", str(out_p),
                    ],
                    check=False,
                )
                if not out_p.exists() or out_p.stat().st_size < 20000:
                    out_p.unlink(missing_ok=True)
                    continue
                ok, qi = screen(out_p, cls, pose)
                if not ok:
                    out_p.unlink(missing_ok=True)
                    continue
                ch_cnt[ch] = ch_cnt.get(ch, 0) + 1
                rec = {
                    "class": cls,
                    "filename": fn,
                    "video_id": vid,
                    "group_id": f"{cls}_{ch}" if ch != "unknown" else f"{cls}_{vid}",
                    "channel_id": ch,
                    "author": yt.author or "unknown",
                    "url": f"https://www.youtube.com/watch?v={vid}",
                    "title": title,
                }
                rec.update(qi)
                cur.append(rec)
                print(
                    f"  [{len(cur):02d}/{TARGET}] OK {fn} | det={qi['screen_det_rate']} "
                    f"u={qi['upper_vis']} l={qi['lower_vis']} | {title[:35]}"
                )
            except Exception:
                pass

    pose.close()

    # Clean sequential renumbering 01..N per class
    final_records = []
    for cls in ["Sit-to-Stand", "Pick-Up", "Hand-Wave"]:
        cls_slug = cls.lower().replace("-", "")
        new_list = []
        for i, r in enumerate(by_cls[cls], 1):
            old_p = RAW_VIDEO_DIR / cls / r["filename"]
            vid = r["video_id"]
            new_fn = f"{cls_slug}_{i:02d}_{vid}.mp4"
            new_p = RAW_VIDEO_DIR / cls / new_fn
            if old_p != new_p and old_p.exists():
                old_p.rename(new_p)
            r["filename"] = new_fn
            new_list.append(r)
        by_cls[cls] = new_list
        final_records.extend(new_list)
        ug = len({x["group_id"] for x in new_list})
        print(f"FINAL {cls}: {len(new_list)} videos (unique groups={ug})")

    fields = [
        "class", "filename", "video_id", "group_id", "channel_id", "author",
        "fps", "frames", "duration_s", "res", "screen_det_rate", "upper_vis", "lower_vis",
        "url", "title",
    ]
    with open(MANIFEST_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in final_records:
            w.writerow({k: r.get(k, "") for k in fields})
    with open(MANIFEST_JSON, "w", encoding="utf-8") as f:
        json.dump(by_cls, f, indent=2, ensure_ascii=False)

    n = len(final_records)
    cols = 5
    rows_n = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows_n, cols, figsize=(15, 2.6 * rows_n))
    axes = np.array(axes).reshape(rows_n, cols)
    for idx in range(rows_n * cols):
        ax = axes[idx // cols, idx % cols]
        ax.axis("off")
        if idx >= n:
            continue
        rec = final_records[idx]
        cap = cv2.VideoCapture(str(RAW_VIDEO_DIR / rec["class"] / rec["filename"]))
        fs = []
        while True:
            ret, fr = cap.read()
            if not ret:
                break
            fs.append(fr)
        cap.release()
        if fs:
            ax.imshow(cv2.cvtColor(fs[len(fs) // 2], cv2.COLOR_BGR2RGB))
        ax.set_title(
            f"[{rec['class']}] {rec['filename'][:18]}\n"
            f"det={float(rec['screen_det_rate']):.2f} u={float(rec['upper_vis']):.2f} l={float(rec['lower_vis']):.2f}",
            fontsize=7.3,
        )
    plt.tight_layout()
    fig.savefig(PREVIEW_PNG, dpi=130)
    plt.close(fig)
    print("Saved final contact sheet:", PREVIEW_PNG, "total=", n)


if __name__ == "__main__":
    main()
