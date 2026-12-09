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
python scripts/p1_2_post_processing.py   # data/raw_keypoints → 후처리
python scripts/p2_create_dataset.py      # 영상 단위 train/val 분할, 30프레임 윈도우 → data/dataset/
python scripts/p3_train_mlp.py           # 학습 → checkpoints/best_mlp.pth
```

원본 영상이 있으면 `data/raw_videos/<Class>/*.mp4`에 두고 `python scripts/p1_create_raw_keypoints.py`로 keypoint를 다시 추출할 수 있습니다.

## 3. Demo
1. 직접 촬영한 테스트 영상의 keypoint를 `data/test_keypoints/<Class>/`에 둡니다. 이 영상은 학습·검증에 쓰지 않습니다.
2. `scripts/p4_predict.py`의 `INPUT_PATH`를 그 파일로 지정합니다.
3. 아래 명령으로 실행합니다.

```bash
python scripts/p4_predict.py
```

클래스별 확률과 예측 라벨이 출력되고, 터미널에 표시되는 Viser 주소에서 3D 포즈를 볼 수 있습니다.

## 4. Results
| Model | Val Accuracy | Macro-F1 |
|---|---:|---:|
| Baseline `ActionMLP` | (fill in) | (fill in) |
| Final model | (fill in) | (fill in) |

Confusion matrix: `results/` (fill in)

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
│   ├── p1_2_post_processing.py      # 후처리
│   ├── p2_create_dataset.py         # 영상 단위 분할 + 윈도우 생성
│   ├── p3_train_mlp.py              # 학습
│   ├── p4_predict.py                # 테스트 입력 예측 + 시각화
│   └── collect_dataset.py, topup_dataset.py, prune_and_refill.py   # 학습 영상 수집·선별 기록 (영상 필요)
├── utils/            # viser_test.py, motion_postproc.py
├── data/
│   ├── manifests/        # video_manifest.csv / .json (출처)
│   ├── raw_keypoints/    # Sit-to-Stand / Pick-Up / Hand-Wave (.npz)
│   ├── test_keypoints/   # 직접 촬영 테스트 keypoint
│   └── dataset/          # labels.json, X/y .npy (p2 생성)
├── checkpoints/      # best_mlp.pth
└── results/          # confusion matrix, 학습 곡선
```
