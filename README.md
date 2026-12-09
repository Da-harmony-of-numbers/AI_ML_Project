# Indoor Action Recognition from 3D Pose (Sit-to-Stand / Pick-Up / Hand-Wave)

MediaPipe BlazePose 3D keypoint로 실내 일상 동작 3가지를 분류합니다. 제공된 베이스라인 MLP(`ActionMLP`)에서 출발합니다.

| Class (folder) | 동작 | 정답 구간 기준 |
|---|---|---|
| `Sit-to-Stand` | 의자에서 일어나기 | 착석 상태에서 엉덩이가 좌면에서 떨어져 무릎·고관절이 펴질 때까지 |
| `Pick-Up` | 바닥 물건 줍기 | 선 자세에서 손이 무릎 아래(바닥) 높이까지 내려갔다가 상체를 세워 복귀할 때까지 |
| `Hand-Wave` | 서서 한 손 흔들기 | 선 자세에서 손을 어깨 높이 이상 들어 좌우로 2회 이상 흔드는 구간 |

라벨 번호는 `p2_create_dataset.py`가 폴더 이름순으로 붙이고 `data/dataset/labels.json`에 저장합니다.

## 1. Environment
Python 3.10

```bash
pip install -r requirements.txt
```

## 2. Training
영상은 저장소에 없으므로 keypoint부터 다시 실행합니다. 프로젝트 루트에서 아래 순서로 실행합니다. **p1_2 → p2 → p3 → p4**

```bash
python scripts/p1_2_post_processing.py   # keypoint → data/processed/{raw, r30, r30_post}  (r30 = PTS 기준 30 Hz 리샘플링)
python scripts/p2_create_dataset.py      # 사람(group_id) 단위 5-fold 분할 + 30프레임 윈도우 → data/dataset/
python scripts/p3_train_mlp.py --exp all # Exp 0~3 학습·평가 → results/, checkpoints/  (CPU 약 5분)
python scripts/analyze_results.py        # 분석 그래프 → results/figures/  (선택)
```

- 실험 하나만 돌리려면 `--exp exp3`처럼 지정합니다.
- 평가 방식: 모든 실험이 같은 사람 단위 5-fold 교차검증을 쓰고, seed 3개 평균 ± 표준편차로 보고합니다. 같은 사람이 학습과 검증에 동시에 들어가지 않습니다.
- 학습 설정은 제공 베이스라인 그대로입니다 (Adam 0.001, batch 16, 30 epochs).
- 위 명령을 두 번 실행해 같은 수치가 나오는 것을 확인했습니다.
- 원본 영상이 있으면 `data/raw_videos/<Class>/*.mp4`에 두고 `python scripts/p1_create_raw_keypoints.py`로 keypoint를 다시 추출할 수 있습니다.

## 3. Demo
직접 촬영한 테스트 영상의 keypoint를 `data/test_keypoints/<Class>/`에 두고 실행합니다. 이 영상은 학습·검증에 쓰지 않습니다.

```bash
python scripts/p4_predict.py --input data/test_keypoints/<Class>/<file>.npz
```

- 기본 체크포인트는 `checkpoints/final_model.pth`(Exp 3)입니다. 베이스라인으로 돌리려면 `--ckpt checkpoints/exp0.pth`를 붙입니다.
- 출력: 1초 윈도우별 예측과 확신도, 클립 전체 확률, 최종 예측 라벨
- 터미널에 표시되는 Viser 주소에서 3D 포즈를 볼 수 있습니다. 출력만 보려면 `--no-viser`를 붙입니다.

## 4. Results
사람 단위 5-fold 교차검증, 36개 클립, seed 3개 평균 ± 표준편차입니다.
- 진단 → 변경 → 결과 → 해석: [`results/experiments.md`](results/experiments.md)
- 그래프를 포함한 상세 분석 (데이터 편중, 실험별 원인, 클립별 변화, 실패 분석, 한계): [`results/analysis.md`](results/analysis.md)

![Experiment progression](results/figures/fig2_progression.png)

| Exp | 바꾼 것 | 윈도우 macro-F1 | 클립 정확도 | 학습−검증 차이 |
|---|---|---:|---:|---:|
| Exp 0 (베이스라인) | 제공 `ActionMLP`, 원본 fps keypoint | 0.567 ± 0.002 | 0.806 ± 0.000 | 0.43 |
| Exp 1 | 30 Hz 리샘플링 (윈도우 = 1.0초) | 0.672 ± 0.012 | 0.778 ± 0.023 | 0.32 |
| Exp 2 | 몸 기준 좌표 (시점·체격 정규화) | 0.722 ± 0.017 | 0.898 ± 0.026 | 0.27 |
| **Exp 3 (최종)** | 모델: 1D Temporal CNN | **0.779 ± 0.051** | **0.907 ± 0.035** | **0.19** |

- 가장 많이 헷갈리는 쌍: Pick-Up → Sit-to-Stand. 남은 오답은 주로 스쿼트식으로 줍는 YouTube Pick-Up 클립입니다.
- 혼동 행렬: `results/exp3/confusion_matrix_window.png`, `results/exp3/confusion_matrix_clip.png`
- 학습 곡선: `results/exp3/learning_curve.png`

## Data
- 학습 영상: 클래스당 12개, 총 36개. 모두 1인 전신 영상입니다.
  - YouTube 영상
  - UTD-MHAD: C. Chen, R. Jafari, N. Kehtarnavaz, "UTD-MHAD: A Multimodal Dataset for Human Action Recognition Utilizing a Depth Camera and a Wearable Inertial Sensor," ICIP 2015
  - Weizmann Actions: L. Gorelick, M. Blank, E. Shechtman, M. Irani, R. Basri, "Actions as Space-Time Shapes," IEEE TPAMI 2007
- 영상별 출처 URL, 인물 그룹(`group_id`), 촬영 각도, FPS는 `data/manifests/video_manifest.csv`에 있습니다.
- 원본 영상과 데모 영상은 저장소에 올리지 않습니다. keypoint(`.npz`)만 포함합니다.

## Structure
```text
├── README.md
├── requirements.txt
├── scripts/
│   ├── p1_create_raw_keypoints.py   # 영상 → MediaPipe 3D keypoint (.npz)
│   ├── p1_2_post_processing.py      # 30 Hz 리샘플링, 후처리
│   ├── p2_create_dataset.py         # 사람 단위 fold 분할 + 윈도우 생성
│   ├── p3_train_mlp.py              # Exp 0~3 학습·평가 (ActionMLP, TemporalCNN)
│   ├── p4_predict.py                # 테스트 입력 예측 + 시각화
│   ├── analyze_results.py           # 분석 그래프·수치 (results/figures/)
│   └── collect_dataset.py, topup_dataset.py, prune_and_refill.py   # 학습 영상 수집·선별 기록 (영상 필요)
├── utils/            # pose_data.py (로드·리샘플링·특징), motion_postproc.py, viser_test.py
├── data/
│   ├── manifests/        # video_manifest.csv (영상별 출처)
│   ├── raw_keypoints/    # Sit-to-Stand / Pick-Up / Hand-Wave (.npz)
│   ├── test_keypoints/   # 직접 촬영 테스트 keypoint
│   └── dataset/          # labels.json, videos.csv (fold), 윈도우 .npz는 p2가 생성
├── checkpoints/      # final_model.pth (= exp3), exp0~exp3.pth
└── results/          # analysis.md, experiments.md, summary.md, figures/, exp*/ 혼동 행렬·학습 곡선·예측
```
