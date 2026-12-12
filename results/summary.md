| Exp | Change | Input | Window acc | Window macro-F1 | Clip acc | Train acc | Train−Val gap |
|---|---|---|---:|---:|---:|---:|---:|
| exp0 | Provided baseline: raw keypoints (source frame rate), 30x99 input, ActionMLP | (30, 99) | 0.948 ± 0.015 | 0.924 ± 0.023 | 0.958 ± 0.017 | 0.991 | 0.043 |
| exp1 | Resample every clip to 30 Hz on PTS so every 30-frame window spans 1.0 s | (30, 99) | 0.811 ± 0.007 | 0.792 ± 0.008 | 0.882 ± 0.020 | 0.883 | 0.072 |
| exp2 | Upper-body shoulder-frame coordinates (12 joints 11..22, shoulder-centred/scaled/yaw-aligned, 30x36) | (30, 36) | 0.912 ± 0.009 | 0.906 ± 0.010 | 0.965 ± 0.010 | 0.979 | 0.067 |
| exp3 | Model: ActionMLP (flatten) -> 1D Temporal CNN with global average pooling (GAP) | (30, 36) | 0.831 ± 0.024 | 0.822 ± 0.024 | 0.861 ± 0.035 | 0.949 | 0.119 |
| exp4 | Architecture fix: GAP -> Temporal Pyramid Pooling (1+2 bins) to preserve start->end order | (30, 36) | 0.836 ± 0.015 | 0.827 ± 0.015 | 0.826 ± 0.039 | 0.951 | 0.115 |
| exp5 | Feature physics: add 1st-order joint velocity Δp (30x36 -> 30x72) for signed swipe direction | (30, 72) | 0.892 ± 0.018 | 0.886 ± 0.017 | 0.903 ± 0.010 | 0.969 | 0.076 |
| exp6 | Augmentation: horizontal mirror + directional label swap (Swipe-Left <-> Swipe-Right) on train folds | (30, 72) | 0.862 ± 0.019 | 0.856 ± 0.018 | 0.889 ± 0.010 | 0.953 | 0.091 |
| exp7 | Hyperparameter: fixed Adam LR -> CosineAnnealingLR (1e-3 -> 0 over 30 epochs) | (30, 72) | 0.852 ± 0.007 | 0.847 ± 0.008 | 0.868 ± 0.026 | 0.970 | 0.118 |
| exp8 | Backbone: Conv2(k=5) -> 4-branch Multi-Scale Dilated TCN (d=1,2,4 + MaxPool + Residual) | (30, 72) | 0.862 ± 0.015 | 0.860 ± 0.015 | 0.854 ± 0.000 | 0.969 | 0.106 |
| exp9 | [Rejected] Bimanual geometry: add 6 hand-crafted wrist channels (30x78 -> higher seed std) | (30, 78) | 0.850 ± 0.012 | 0.847 ± 0.011 | 0.868 ± 0.026 | 0.965 | 0.115 |
| exp10 | Calibration: CrossEntropy label_smoothing=0.05 on Exp 8 MS-TCN to curb wrong-window overconfidence | (30, 72) | 0.862 ± 0.011 | 0.859 ± 0.010 | 0.896 ± 0.000 | 0.967 | 0.105 |
