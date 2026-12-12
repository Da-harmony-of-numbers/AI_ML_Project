# final-project : motion-cognition inference for touchless media

MediaPipe BlazePose 3D 키포인트(`pose_world_landmarks`)로부터 상반신 동작의 시공간 운동학을 인지·추론하여 비접촉 미디어·발표 제어 명령 3종(`Clap` / `Swipe-Left` / `Swipe-Right`)을 분류하는 딥러닝 파이프라인입니다. 제공된 베이스라인 `ActionMLP`(`388.7K` params)에서 출발해 시간축 정규화(`30 Hz`), 상반신 어깨 기준 좌표계(`upper_norm`), `Temporal Pyramid Pooling (1+2)`, 1차 관절 속도(`Δp`), 방향 라벨 스왑 미러 증강(`SL↔SR`), `CosineAnnealingLR`, **4분기 다중 팽창 `MS-TCN` 백본(`MSTemporalPyramidCNN`)**, 그리고 오답 과신 억제용 `Label Smoothing(0.05)`까지 **1회 1요소 인과 실험(`Exp 0 → Exp 10`, 최종 설계 모델 `Exp 10`: `30.4K` params, `12.8×` 경량화)**을 수행했습니다.

| Class (Folder) | 제스처 역할 | 동작 정의 (카메라/시청자 화면 기준) |
|---|---|---|
| `Clap` (`0`) | 재생·일시정지 / 확인 | 가슴·상반신 앞에서 양손을 마주쳐 박수 치는 주기 동작 |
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

원본 영상과 데모 영상은 제출 규정에 따라 저장소에 포함하지 않으며, 추출된 3D 키포인트(`.npz`)만으로 전체 파이프라인을 동일하게 재현할 수 있습니다. 프로젝트 루트에서 아래 순서대로 실행합니다.

```bash
# 1) 30 Hz PTS 리샘플링 및 후처리 (data/raw_keypoints -> data/processed/{raw, r30, r30_post})
python scripts/p1_2_post_processing.py

# 2) 피험자·세션(24개 고유 group_id) 단위 5-fold 분할 + 30프레임 슬라이딩 윈도우 생성 (data/dataset/)
python scripts/p2_create_dataset.py

# 3) 인과 실험 체인 Exp 0~10 전체 학습·평가 (results/, checkpoints/)
python scripts/p3_train_mlp.py --exp all

# 4) 최종 설계 모델(Exp 10) vs 베이스라인(Exp 0) 독립 테스트셋 평가 (results/test_eval/)
python scripts/p4_predict.py --eval-test

# 5) 아키텍처 다이어그램 및 분석 그래프 8종 재생성 (results/figures/, results/experiments.md)
python scripts/make_arch_diagram.py
python scripts/analyze_results.py
```

- 단일 실험만 실행하려면 `python scripts/p3_train_mlp.py --exp exp10`처럼 지정할 수 있습니다.
- 모든 실험은 동일 피험자·촬영 세션(`24`개 고유 `group_id`: `UTD 8 + YouTube 8 + Smart-TV 8`)이 학습과 검증에 절대 겹치지 않는 `StratifiedGroupKFold(n_splits=5)` × `3`개 모델 시드(`0, 1, 2`)로 평가하며, `48`개 소표본(`1 clip = 2.1%p`)의 단일 분할 편향을 배제하기 위해 `results/cv_multiseed_splits.json`에 **5개 분할 시드(`0~4`) × 3개 모델 시드(실험당 75회 학습) 평균 ± 분할 표준편차**를 함께 기록합니다.
- 원본 영상이 로컬 `data/raw_videos/<Class>/*.mp4`에 있는 경우 `python scripts/p1_create_raw_keypoints.py`로 키포인트를 처음부터 재추출할 수 있습니다.

---

## 3. Demo & Inference

독립 테스트 키포인트(`.npz`)에 대한 단일 추론 및 Viser 3D 시각화:

```bash
# 단일 클립 추론 (터미널 확률 출력 + Viser 3D 뷰어)
python scripts/p4_predict.py --input data/test_keypoints/Clap/test_clap_01_front.npz

# 터미널 출력만 확인 (Viser 없이)
python scripts/p4_predict.py --input data/test_keypoints/Swipe-Left/test_sl_04_oblique.npz --no-viser

# 베이스라인(Exp 0)과 비교 추론
python scripts/p4_predict.py --input data/test_keypoints/Swipe-Right/test_sr_04_front.npz --ckpt checkpoints/exp0.pth --no-viser
```

로컬에 테스트 원본 영상(`data/test_videos/<Class>/*.mp4`)이 있는 경우, 프라이버시 배경·얼굴 블러가 적용된 OpenCV 스켈레톤·확신도 오버레이 데모 MP4를 생성할 수 있습니다 (`p1` 키포인트 추출과 `--eval-test` 정량 평가는 항상 블러 없는 원본에서 수행합니다):

```bash
python scripts/p4_predict.py --build-demo --out outputs/demo_final.mp4 --blur-bg --blur-face
```

---

## 4. Results Summary

### 4-1. Model Architecture (`Exp 10` Final Design Model vs. `Exp 0` Baseline)

![Model architecture](results/figures/fig0_architecture.png)

### 4-2. 5-Fold Person-Level CV (`48` Symmetric Clips, `24` True Person Groups, `5 Splits × 3 Seeds`)

![Causal experiment progression](results/figures/fig2_progression.png)

> **CV 해석 유의사항**: `48`개 소표본에서는 클립 1개가 `2.1%p`에 해당하여 분할 시드에 따라 `±2~4%p` 변동이 발생하므로, 각 단계의 채택은 단순 CV 수치 미세 차이뿐 아니라 직전 단계의 물리적·구조적 결함 진단 근거에 기반합니다. 특히 **`exp0`(`raw` fps, `97`윈도우)**은 학습 상반신 데이터의 출처·FPS 겹침(`30fps=YouTube Clap`, `15fps=Smart-TV Swipe`) 지름길로 인해 CV 점수가 부풀려지며, `30 Hz` `189`윈도우 기반인 `exp1~exp10`과 윈도우 지표를 직접 비교할 수 없습니다.

| Exp | 변경 내용 (1회 1요소) | 입력 (윈도우) | 파라미터 | 5-Split Win Macro-F1 | 5-Split Clip Acc | 과신 `P(p>0.8\|wrong)` | 결정 |
|---|---|---|---:|---:|---:|---:|:---:|
| `exp0` | 제공 베이스라인 (`raw` fps, `ActionMLP`) | `(30, 99)` (`97w*`) | `388,739` | `0.897 ± 0.031*` | `0.921 ± 0.027*` | `63.3%` | 기준선(FPS 지름길) |
| `exp1` | `30 Hz` PTS 리샘플링 (`1.0 s` 윈도우 통일) | `(30, 99)` (`189w`) | `388,739` | `0.790 ± 0.009` | `0.831 ± 0.024` | `17.2%` | 채택(필수 정규화) |
| `exp2` | 상반신 어깨 좌표 (`upper_norm`, 12관절) | `(30, 36)` (`189w`) | `146,819` | `0.909 ± 0.010` | `0.957 ± 0.014` | `43.4%` | 채택(하체 노이즈 제거) |
| `exp3` | `ActionMLP → 1D Temporal CNN (GAP)` | `(30, 36)` (`189w`) | `32,579` | `0.859 ± 0.011` | `0.865 ± 0.026` | `36.2%` | 채택(이동 불변 백본) |
| `exp4` | 풀링 수정: `GAP → TPP (1+2 bins)` | `(30, 36)` (`189w`) | `32,963` | `0.873 ± 0.013` | `0.894 ± 0.014` | `44.7%` | 채택(시간 순서 보존) |
| `exp5` | 1차 관절 속도 `Δp` 추가 (`upper_vel`) | `(30, 72)` (`189w`) | `44,483` | `0.872 ± 0.013` | `0.892 ± 0.024` | `46.3%` | 채택(방향 속도 부호) |
| `exp6` | 미러 + 방향 라벨 스왑 (`SL↔SR`, 학습 fold) | `(30, 72)` (`189w`) | `44,483` | `0.886 ± 0.012` | `0.904 ± 0.018` | `42.8%` | 채택(양손 일반화) |
| `exp7` | `CosineAnnealingLR (1e-3 → 0, 30ep)` | `(30, 72)` (`189w`) | `44,483` | `0.891 ± 0.013` | `0.897 ± 0.020` | `34.7%` | 채택(수렴 안정화) |
| `exp8` | **4분기 다중 팽창 `MS-TCN` (`d=1,2,4+MaxPool`)** | `(30, 72)` (`189w`) | **`30,435`** | `0.893 ± 0.017` | `0.906 ± 0.031` | `34.6%` | **채택(`-31.6%` 경량화)** |
| `exp9` | 수작업 양손 기하 6채널 추가 (`30×78`) | `(30, 78)` (`189w`) | `32,355` | `0.884 ± 0.019` | `0.917 ± 0.028` | `37.5%` | 기각(`exp8` 복귀) |
| **`exp10`** | **`Label Smoothing (0.05)` 과신 억제** | **`(30, 72)` (`189w`)** | **`30,435`** | **`0.892 ± 0.018`** | **`0.910 ± 0.037`** | **`26.1%`** | **최종 설계(CNN 최저 과신)** |

### 4-3. 독립 테스트셋 평가 (`24`개 직접 촬영 웹캠 영상, `148`개 윈도우) 및 개발 경위·한계

| 모델 | Test Window Acc | Test Window Macro-F1 | Test Clip Acc | `Clap` (9) | `Swipe-Left` (7) | `Swipe-Right` (8) | `Front 0°` (12) | `Oblique 35°` (10) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Baseline (`exp0.pth`)** | `42.6%` (`63/148`) | `0.371` | `50.0%` (`12/24`) | `88.9%` (`8/9`) | `57.1%` (`4/7`) | `0.0%` (`0/8`) | `58.3%` (`7/12`) | `40.0%` (`4/10`) |
| **Final (`final_model.pth` = `exp10`)** | **`83.8%`** (`+41.2%p`) | **`0.839`** (`+0.468`) | **`87.5%`** (`21/24`, `+37.5%p`) | **`100%`** (`9/9`) | **`100%`** (`7/7`) | **`62.5%`** (`5/8`) | **`91.7%`** (`+33.3%p`) | **`90.0%`** (`+50.0%p`) |

- **통계적 유의성**: `24`개 클립 중 `9`개가 오답→정답으로 개선되고 정답→오답 악화는 `0`개입니다 (**McNemar exact `p = 0.004`**, `21/24`의 95% Wilson 신뢰구간 **`69.0% ~ 95.7%`**).
- **1·2차 설계 모델 검증 경위 및 한계 투명 공개**:
  1. 1차 설계 모델(`exp7`, 전신 `UTD+KTH` Clap 사용) 평가에서 `45.8% (11/24, Clap 0/9)`가 관찰되어 학습 `Clap`에만 상반신 샘플이 없던 프레이밍 편향을 확인한 뒤, `KTH`를 공개 YouTube 상반신 박수 8개로 교체하고 CV 기준으로 2차(최종) 설계 모델(`exp10`, `87.5%`)을 확정했습니다(테스트 클립·임계값 튜닝은 없었으나 테스트 실패 모드를 1회 참조한 한계가 있음).
  2. 상반신 학습 데이터에서 `Clap`(YouTube `30 fps`)과 `Swipe`(Smart-TV `15 fps`)의 출처·원본 FPS가 클래스와 겹치며, 독립 테스트셋은 1인 피험자 `24`개 클립(첫 평가 전 촬영 개시 예비 테이크 `#01` 1건 제외 및 녹화 종료 버튼 조작 말미 `0.70 s` 일괄 절단; `55°` 급사선은 `n=2` 사례 관찰)으로 구성되어 있습니다.
- 상세 인과 로그 (진단 → 변경 → 결과 → 해석): [`results/experiments.md`](results/experiments.md)
- 정량 분석 및 잔여 실패 사례 3건(`3/24`: 복귀 스트로크 2건 + `55°` 교차 가림 1건) 고찰: [`results/analysis.md`](results/analysis.md)

---

## 5. Data Sources & Citations

- **학습 데이터 (`48`개 클립 — 클래스당 `전신 8 + 상반신 8 = 16`개 완전 대칭, `data/manifests/video_manifest.csv`)**:
  - **UTD-MHAD (`24`개, 전신)**: C. Chen, R. Jafari, N. Kehtarnavaz, *"UTD-MHAD: A Multimodal Dataset for Human Action Recognition Utilizing a Depth Camera and a Wearable Inertial Sensor,"* IEEE ICIP 2015. (`a1` Swipe-Left, `a2` Swipe-Right, `a4` Clap; `s1~s8`)
  - **Smart-TV Gesture Recognition Dataset (`16`개, 상반신 웹캠)**: `imsparsh/Gesture-Recognition-Dataset` (GitHub, `Left_Swipe` / `Right_Swipe` 1인 상반신 클립 선별 후 화면 방향 정렬)
  - **Public YouTube Upper-Body Clapping Videos (`8`개, 상반신·착석)**: 서로 다른 8개 공개 채널의 1인 상반신·착석 박수 영상 (각 영상의 URL, 채널명, 추출 구간 초는 `data/manifests/video_manifest.csv`에 전수 기록).
- **독립 테스트 데이터 (`24`개 클립, `data/manifests/test_manifest.csv`)**:
  - `2026-12-11` MacBook 웹캠 직접 촬영 (정면 `0°` `12`개 / 사선 `35°` `10`개 / 급사선 `55°` `2`개; `data/test_keypoints/`에 키포인트만 포함, 원본·데모 영상은 저장소 제외).

---

## 6. Repository Structure

```text
├── README.md
├── requirements.txt
├── scripts/
│   ├── p1_create_raw_keypoints.py   # 영상 → MediaPipe 3D 키포인트 (.npz)
│   ├── p1_2_post_processing.py      # 30 Hz PTS 리샘플링 및 후처리
│   ├── p2_create_dataset.py         # 사람(group_id) 단위 5-fold 분할 + 윈도우 생성
│   ├── p3_train_mlp.py              # Exp 0~10 학습·평가 (ActionMLP, CNN-GAP, CNN-TPP, MS-TCN+TPP)
│   ├── p4_predict.py                # 단일 추론, 독립 테스트 평가(--eval-test), 블러 오버레이(--build-demo)
│   ├── make_arch_diagram.py         # 딥러닝 레이어 블록 아키텍처 도식 생성 (fig0_architecture.png)
│   └── analyze_results.py           # 보고서용 그래프 8종(fig1~fig8) 및 experiments.md 생성
├── utils/
│   ├── pose_data.py                 # 로드, 30 Hz 리샘플링, upper_norm / upper_vel / upper_vel_pair, 라벨 스왑 미러
│   ├── motion_postproc.py           # 4단계 모션 후처리 (Assignment 03)
│   └── viser_test.py                # 3D 스켈레톤 Viser 시각화
├── data/
│   ├── manifests/                   # video_manifest.csv (48 학습), test_manifest.csv (24 테스트)
│   ├── raw_keypoints/               # Clap / Swipe-Left / Swipe-Right 학습 키포인트 (.npz)
│   ├── test_keypoints/              # 직접 촬영 독립 테스트 키포인트 (.npz)
│   └── dataset/                     # labels.json, videos.csv (5-fold 분할)
├── checkpoints/                     # final_model.pth (= exp10), exp0~exp10.pth
└── results/                         # analysis.md, experiments.md, summary.md, figures/, exp0~exp10/, test_eval/
```
