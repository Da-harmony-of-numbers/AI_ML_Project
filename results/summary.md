| Exp | Change | Input | Window acc | Window macro-F1 | Clip acc | Train acc | Train−Val gap |
|---|---|---|---:|---:|---:|---:|---:|
| exp0 | Provided baseline: raw keypoints (source frame rate), 30x99 input, ActionMLP | (30, 99) | 0.572 ± 0.003 | 0.567 ± 0.002 | 0.806 ± 0.000 | 1.000 | 0.428 |
| exp1 | Resample every clip to 30 Hz on PTS, so each 30-frame window spans 1.0 s | (30, 99) | 0.672 ± 0.012 | 0.672 ± 0.012 | 0.778 ± 0.023 | 0.995 | 0.323 |
| exp2 | Body-frame coordinates: rotate about the vertical axis so the hip line is +x, scale by torso length | (30, 99) | 0.726 ± 0.011 | 0.722 ± 0.017 | 0.898 ± 0.026 | 0.992 | 0.266 |
| exp3 | Model: ActionMLP (flatten, ~0.4M params) -> 1D temporal CNN (shared filters over time, ~0.05M params) | (30, 99) | 0.787 ± 0.051 | 0.779 ± 0.051 | 0.907 ± 0.035 | 0.975 | 0.187 |
