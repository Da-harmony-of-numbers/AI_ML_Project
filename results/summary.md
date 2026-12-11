| Exp | Change | Input | Window acc | Window macro-F1 | Clip acc | Train acc | Train−Val gap |
|---|---|---|---:|---:|---:|---:|---:|
| exp0 | Provided baseline: raw keypoints (source frame rate), 30x99 input, ActionMLP | (30, 99) | 0.897 ± 0.016 | 0.860 ± 0.022 | 0.875 ± 0.017 | 0.961 | 0.065 |
| exp1 | Resample every clip to 30 Hz on PTS so every 30-frame window spans 1.0 s | (30, 99) | 0.810 ± 0.012 | 0.791 ± 0.015 | 0.840 ± 0.035 | 0.892 | 0.082 |
| exp2 | Upper-body shoulder-frame coordinates (12 joints 11..22, shoulder-centred/scaled/yaw-aligned, 30x36) | (30, 36) | 0.909 ± 0.023 | 0.903 ± 0.025 | 0.965 ± 0.020 | 0.982 | 0.073 |
| exp3 | Model: ActionMLP (flatten) -> 1D Temporal CNN with global average pooling (GAP) | (30, 36) | 0.890 ± 0.022 | 0.882 ± 0.024 | 0.882 ± 0.026 | 0.960 | 0.070 |
| exp4 | Architecture fix: GAP -> Temporal Pyramid Pooling (1+2 bins) to preserve start->end order | (30, 36) | 0.916 ± 0.018 | 0.910 ± 0.020 | 0.938 ± 0.017 | 0.967 | 0.051 |
| exp5 | Feature physics: add 1st-order joint velocity Δp (30x36 -> 30x72) for signed swipe direction | (30, 72) | 0.926 ± 0.015 | 0.921 ± 0.016 | 0.951 ± 0.010 | 0.979 | 0.053 |
| exp6 | Augmentation: horizontal mirror + directional label swap (Swipe-Left <-> Swipe-Right) on train folds | (30, 72) | 0.916 ± 0.014 | 0.911 ± 0.014 | 0.951 ± 0.026 | 0.965 | 0.049 |
| exp7 | Hyperparameter: fixed Adam LR -> CosineAnnealingLR (1e-3 -> 0 over 30 epochs) | (30, 72) | 0.927 ± 0.009 | 0.922 ± 0.010 | 0.972 ± 0.026 | 0.981 | 0.054 |
