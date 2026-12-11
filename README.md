# Touchless Presentation & Media Gesture Controller from 3D Pose (`Clap` / `Swipe-Left` / `Swipe-Right`)

MediaPipe BlazePose 3D 키포인트(`pose_world_landmarks`)로 비접촉 발표·미디어 제어용 상반신 제스처 3종을 분류합니다. 제공된 베이스라인 `ActionMLP`에서 출발해 시간축 정규화(`30 Hz`), 상반신 어깨 기준 좌표계(`upper_norm`), 1D Temporal CNN + Temporal Pyramid Pooling(`TPP`), 1차 관절 속도(`Δp`), 방향성 라벨 스왑 미러 증강(`SL↔SR`), `CosineAnnealingLR`까지 **1회 1요소 인과 실험(`Exp 0 → Exp 7`)**을 수행했습니다.

| Class (Folder) | 제스처 역할 | 동작 정의 (카메라/시청자 화면 기준) |
|---|---|---|
| `Clap` (`0`) | 재생·일시정지 / 확인 | 가슴 앞에서 양손을 마주쳐 박수 치는 동작 |
| `Swipe-Left` (`1`) | 이전 슬라이드 / 이전 곡 | 한 손이 화면 **오른쪽 → 왼쪽(`Δx < 0`)**으로 수평 이동하는 동작 |
| `Swipe-Right` (`2`) | 다음 슬라이드 / 다음 곡 | 한 손이 화면 **왼쪽 → 오른쪽(`Δx > 0`)**으로 수평 이동하는 동작 |

라벨 번호는 `p2_create_dataset.py`가 폴더 이름 알파벳순으로 부여하고 `data/dataset/labels.json`에 저장합니다.

---

## 1. Environment (Python Version & Package Installation)

- **Python**: `3.10` (`3.10.22` 검증 완료)

```bash
pip install -r requirements.txt
```

---

## 2. Training & Reproducibility (`p1_2 → p2 → p3 → p4`)

원본 영상과 데모 영상은 제출 규정에 따라 저장소에 포함하지 않으며, 추출된 3D 키포인트(`.npz`)부터 전체 파이프라인을 재현할 수 있습니다. 프로젝트 루트에서 아래 순서대로 실행합니다.

```bash
# 1) 30 Hz PTS 리샘플링 및 후처리 (data/raw_keypoints -> data/processed/{raw, r30, r30_post})
python scripts/p1_2_post_processing.py

# 2) 피험자(group_id) 단위 5-fold 분할 + 30프레임 슬라이딩 윈도우 생성 (data/dataset/)
python scripts/p2_create_dataset.py

# 3) 인과 실험 체인 Exp 0~7 전체 학습·평가 (results/, checkpoints/, CPU 약 5분)
python scripts/p3_train_mlp.py --exp all

# 4) 동결된 최종 모델(Exp 7) vs 베이스라인(Exp 0) 독립 테스트셋 1회 평가 (results/test_eval/)
python scripts/p4_predict.py --eval-test

# 5) 분석 그래프 8종 및 실험 요약 문서 재생성 (results/figures/, results/experiments.md)
python scripts/analyze_results.py
```

- 단일 실험만 실행하려면 `python scripts/p3_train_mlp.py --exp exp7`처럼 지정할 수 있습니다.
- 모든 실험은 동일 피험자(`31`개 `group_id`)가 학습과 검증에 겹치지 않는 `StratifiedGroupKFold(n_splits=5, seed=42)` × `3`개 시드(`0, 1, 2`) 평균 ± 표준편차로 평가합니다.
- 원본 영상이 로컬 `data/raw_videos/<Class>/*.mp4`에 있는 경우 `python scripts/p1_create_raw_keypoints.py`로 키포인트를 처음부터 재추출할 수 있습니다.

---

## 3. Demo & Inference

독립 테스트 키포인트(`.npz`)에 대한 단일 추론 및 Viser 3D 시각화:

```bash
# 단일 클립 추론 (터미널 확률 출력 + Viser 3D 뷰어)
python scripts/p4_predict.py --input data/test_keypoints/Swipe-Left/test_sl_04_oblique.npz

# 터미널 출력만 확인 (Viser 없이)
python scripts/p4_predict.py --input data/test_keypoints/Swipe-Left/test_sl_04_oblique.npz --no-viser

# 베이스라인(Exp 0)과 비교 추론
python scripts/p4_predict.py --input data/test_keypoints/Swipe-Right/test_sr_08_hard_oblique.npz --ckpt checkpoints/exp0.pth --no-viser
```

로컬에 테스트 원본 영상(`data/test_videos/<Class>/*.mp4`)이 있는 경우, 프라이버시 배경·얼굴 블러가 적용된 OpenCV 스켈레톤·확신도 오버레이 MP4를 렌더링할 수 있습니다 (`p1` 키포인트 추출과 `--eval-test` 정량 평가는 항상 블러 없는 원본에서 수행합니다):

```bash
python scripts/p4_predict.py --build-demo --out outputs/demo_final.mp4 --blur-bg --blur-face
```

---

## 4. Results Summary

### 4-1. 5-Fold Person-Level CV (`48`개 학습 클립, `31`명 그룹 × `3` seeds)

![Causal experiment progression](results/figures/fig2_progression.png)

| Exp | 변경 내용 (1회 1요소) | 입력 차원 | 파라미터 | Window Macro-F1 | Clip Acc | 상반신 웹캠(`imsparsh`) | Train−Val Gap |
|---|---|---|---:|---:|---:|---:|---:|
| `exp0` | 제공 베이스라인 (`raw`, `ActionMLP`) | `(30, 99)` | `388,739` | `0.860 ± 0.022` | `0.875 ± 0.017` | `68.8%` | `0.065` |
| `exp1` | `30 Hz` PTS 리샘플링 (`1.0 s` 윈도우) | `(30, 99)` | `388,739` | `0.791 ± 0.015` | `0.840 ± 0.035` | `62.5%` | `0.082` |
| `exp2` | 상반신 어깨 좌표 (`upper_norm`, 12관절) | `(30, 36)` | `146,819` | `0.903 ± 0.025` | `0.965 ± 0.020` | `87.5%` | `0.073` |
| `exp3` | `ActionMLP → 1D Temporal CNN (GAP)` | `(30, 36)` | `32,579` | `0.882 ± 0.024` | `0.882 ± 0.026` | `81.2%` | `0.070` |
| `exp4` | 아키텍처 수정: `GAP → TPP (1+2 bins)` | `(30, 36)` | `32,963` | `0.910 ± 0.020` | `0.938 ± 0.017` | `93.8%` | `0.051` |
| `exp5` | 1차 관절 속도 `Δp` 추가 (`upper_vel`) | `(30, 72)` | `44,483` | `0.921 ± 0.016` | `0.951 ± 0.010` | `93.8%` | `0.053` |
| `exp6` | 미러 + 방향 라벨 스왑 (`SL↔SR`, 학습 fold) | `(30, 72)` | `44,483` | `0.911 ± 0.014` | `0.951 ± 0.026` | `100.0%` | `0.049` |
| **`exp7`** | **`CosineAnnealingLR` (최종 동결 모델)** | **`(30, 72)`** | **`44,483`** | **`0.922 ± 0.010`** | **`0.972 ± 0.026`** | **`100.0%`** | `0.054` |

### 4-2. 독립 테스트셋 1회 평가 (`24`개 직접 촬영 웹캠 영상, `148`개 윈도우 — Zero-Leakage)

| 모델 | Test Window Acc | Test Window Macro-F1 | Test Clip Acc | `Swipe-Left` (7) | `Swipe-Right` (8) | `Clap` (9) | `Oblique 55°` (2) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Baseline (`exp0.pth`)** | `37.2%` | `0.359` | `41.7%` (`10/24`) | `57%` (`4/7`) | `0%` (`0/8`) | `67%` (`6/9`) | `50%` (`1/2`) |
| **Final (`final_model.pth` = `exp7`)** | **`54.0%`** | **`0.435`** | **`45.8%`** (`11/24`) | **`100%`** (`7/7`) | **`50%`** (`4/8`) | `0%` (`0/9`) | **`100%`** (`2/2`) |

- 상세 인과 로그 (진단 → 변경 → 결과 → 해석): [`results/experiments.md`](results/experiments.md)
- 정량 실패 원인 분석 (`Clap` 착석 손 높이 `y` 도메인 숏컷, `Swipe-Right` 오른손 전환 및 복귀 스트로크): [`results/analysis.md`](results/analysis.md)

---

## 5. Data Sources & Citations

- **학습 데이터 (`48`개 클립, `data/manifests/video_manifest.csv`)**:
  - **UTD-MHAD (`24`개)**: C. Chen, R. Jafari, N. Kehtarnavaz, *"UTD-MHAD: A Multimodal Dataset for Human Action Recognition Utilizing a Depth Camera and a Wearable Inertial Sensor,"* IEEE ICIP 2015. (`a1` Swipe-Left, `a2` Swipe-Right, `a4` Clap; `s1~s8`)
  - **KTH Human Action Database (`8`개)**: C. Schuldt, I. Laptev, B. Caputo, *"Recognizing Human Actions: A Local SVM Approach,"* ICPR 2004. (`handclapping` indoor `d4`; `person01~08`)
  - **Smart-TV Gesture Recognition Dataset (`16`개)**: `imsparsh/Gesture-Recognition-Dataset` (GitHub, `Left_Swipe` / `Right_Swipe`, 웹캠 상반신 1인 클립 선별 후 화면 방향 정렬)
- **독립 테스트 데이터 (`24`개 클립, `data/manifests/test_manifest.csv`)**:
  - `2026-12-11` MacBook 웹캠 직접 촬영 (정면 `0°` / 사선 `35°` / 급사선 `55°`, `data/test_keypoints/`에 3D 키포인트만 포함, 원본·데모 영상은 저장소 제외).

---

## 6. Repository Structure

```text
├── README.md
├── requirements.txt
├── scripts/
│   ├── p1_create_raw_keypoints.py   # 영상 → MediaPipe 3D 키포인트 (.npz)
│   ├── p1_2_post_processing.py      # 30 Hz PTS 리샘플링 및 후처리
│   ├── p2_create_dataset.py         # 사람(group_id) 단위 5-fold 분할 + 윈도우 생성
│   ├── p3_train_mlp.py              # Exp 0~7 학습·평가 (ActionMLP, TemporalCNN, TemporalPyramidCNN)
│   ├── p4_predict.py                # 단일 추론, 독립 테스트 평가(--eval-test), 블러 오버레이(--build-demo)
│   └── analyze_results.py           # 보고서용 그래프 8종 및 experiments.md 생성
├── utils/
│   ├── pose_data.py                 # 로드, 30 Hz 리샘플링, upper_norm / upper_vel, 방향 라벨 스왑 미러
│   ├── motion_postproc.py           # 4단계 모션 후처리 (Assignment 03)
│   └── viser_test.py                # 3D 스켈레톤 Viser 시각화
├── data/
│   ├── manifests/                   # video_manifest.csv (48 학습), test_manifest.csv (24 테스트)
│   ├── raw_keypoints/               # Clap / Swipe-Left / Swipe-Right 학습 키포인트 (.npz)
│   ├── test_keypoints/              # 직접 촬영 독립 테스트 키포인트 (.npz)
│   └── dataset/                     # labels.json, videos.csv (5-fold 분할)
├── checkpoints/                     # final_model.pth (= exp7), exp0~exp7.pth
└── results/                         # analysis.md, experiments.md, summary.md, figures/, exp0~exp7/, test_eval/
```
