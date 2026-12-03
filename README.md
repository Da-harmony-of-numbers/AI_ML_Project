# Human Action Recognition (Sit-to-Stand / Pick-Up / Hand Wave)

MediaPipe BlazePose 3D keypoint 기반 실내 동작 3-class 분류 (Baseline MLP)

| Class | 동작 |
|---|---|
| `SitToStand` | 의자에 앉았다가 일어나기 |
| `PickUp` | 허리와 무릎을 굽혀 바닥 물건 줍기 |
| `HandWave` | 제자리에 서서 한 손 흔들기 |

## Environment
Python 3.10

```bash
cd final_project_github
pip install -r requirements.txt
```

## Pipeline
`final_project_github/` 폴더에서 실행합니다.

1. `python scripts/p1_create_raw_keypoints.py` — `data/raw_videos/<Class>/*.mp4` → `data/raw_keypoints/<Class>/*.npz`
2. `python scripts/p1_2_post_processing.py` — 지면 정렬 후처리
3. `python scripts/p2_create_dataset.py` — 영상 단위 train/val 분할, 30프레임 윈도우 생성 → `data/dataset/`
4. `python scripts/p3_train_mlp.py` — 학습 → `checkpoints/best_mlp.pth`
5. `python scripts/p4_predict.py` — `data/test_keypoints/` 입력 예측 + viser 시각화 (demo)

영상이 저장소에 없으므로 다른 사람은 2단계(`p1_2`)부터 실행합니다: p1_2 → p2 → p3 → p4

## Results
Accuracy: (fill in) / Confusion matrix: `final_project_github/results/confusion_matrix.png`

## Structure
```text
final_project_github/
├── requirements.txt
├── scripts/            # p1 – p4 .py
├── utils/              # viser_test.py
├── data/
│   ├── dataset/        # labels.json (+ X/y .npy)
│   ├── raw_keypoints/  # SitToStand / PickUp / HandWave (keypoints only)
│   └── test_keypoints/ # 직접 촬영한 독립 테스트 keypoints
├── checkpoints/        # best_mlp.pth
└── results/            # accuracy, confusion matrix
```

## Note
Raw videos are not included (personal information).
