| Exp | Change | Input | Window acc | Window macro-F1 | Clip acc | Train acc | Train−Val gap |
|---|---|---|---:|---:|---:|---:|---:|
| exp0 | Provided baseline: raw keypoints (source frame rate), 30x99 input, ActionMLP | (30, 99) | 0.893 ± 0.018 | 0.854 ± 0.023 | 0.903 ± 0.026 | 0.982 | 0.089 |
| exp1 | Resample every clip to 30 Hz on PTS so every 30-frame window spans 1.0 s | (30, 99) | 0.755 ± 0.011 | 0.729 ± 0.016 | 0.771 ± 0.034 | 0.892 | 0.137 |
| exp2 | Upper-body shoulder-frame coordinates (12 joints 11..22, shoulder-centred/scaled/yaw-aligned, 30x36) | (30, 36) | 0.907 ± 0.002 | 0.898 ± 0.002 | 0.958 ± 0.017 | 0.979 | 0.073 |
| exp3 | Model: ActionMLP (flatten) -> 1D Temporal CNN with global average pooling (GAP) | (30, 36) | 0.898 ± 0.011 | 0.885 ± 0.012 | 0.917 ± 0.017 | 0.940 | 0.042 |
| exp4 | Architecture fix: GAP -> Temporal Pyramid Pooling (1+2 bins) to preserve start->end order | (30, 36) | 0.899 ± 0.011 | 0.889 ± 0.013 | 0.917 ± 0.017 | 0.949 | 0.049 |
| exp5 | Feature physics: add 1st-order joint velocity Δp (30x36 -> 30x72) for signed swipe direction | (30, 72) | 0.919 ± 0.017 | 0.910 ± 0.019 | 0.917 ± 0.017 | 0.964 | 0.045 |
| exp6 | Augmentation: horizontal mirror + directional label swap (Swipe-Left <-> Swipe-Right) on train folds | (30, 72) | 0.875 ± 0.016 | 0.864 ± 0.017 | 0.875 ± 0.017 | 0.954 | 0.079 |
| exp7 | Hyperparameter: fixed Adam LR -> CosineAnnealingLR (1e-3 -> 0 over 30 epochs) | (30, 72) | 0.905 ± 0.015 | 0.896 ± 0.015 | 0.896 ± 0.000 | 0.975 | 0.071 |
| exp8 | Backbone: Conv2(k=5) -> 4-branch Multi-Scale Dilated TCN (d=1,2,4 + MaxPool + Residual) | (30, 72) | 0.914 ± 0.002 | 0.907 ± 0.003 | 0.938 ± 0.000 | 0.972 | 0.059 |
| exp9 | Bimanual geometry: add height-invariant wrist interaction channels (L_WR-R_WR, ||d||, Δd, sym_vx -> 30x78) | (30, 78) | 0.903 ± 0.017 | 0.897 ± 0.018 | 0.944 ± 0.026 | 0.968 | 0.065 |
| exp10 | Calibration: CrossEntropy label_smoothing=0.05 on Exp 8 MS-TCN to curb wrong-window overconfidence | (30, 72) | 0.915 ± 0.000 | 0.909 ± 0.002 | 0.958 ± 0.017 | 0.974 | 0.059 |
| exp11 | Channel regularization: add Dropout1d(0.15) inside stem & MS-TCN block | (30, 72) | 0.924 ± 0.005 | 0.916 ± 0.006 | 0.910 ± 0.010 | 0.927 | 0.003 |
