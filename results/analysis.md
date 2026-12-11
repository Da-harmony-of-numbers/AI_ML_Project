# 실험 분석 및 독립 테스트 실패 고찰 (Touchless Media Gesture Controller)

본 문서는 비접촉 발표·미디어 제스처 컨트롤러(`Clap` / `Swipe-Left` / `Swipe-Right`)의 대칭형 데이터셋 설계, 5-fold 사람 단위 교차검증 인과 실험(`Exp 0 → Exp 11`, 최종 동결 `Exp 10`: `MS-TCN + TPP + Label Smoothing`), 그리고 24개 독립 직접 촬영 웹캠 테스트셋 평가(`Clip Acc 87.5%`, `Window Acc 83.8%`) 및 잔여 실패 사례(`3/24`) 분석을 정리합니다. 모든 수치는 [`results/figures/analysis_numbers.json`](figures/analysis_numbers.json) 및 [`results/test_eval/test_metrics.json`](test_eval/test_metrics.json)과 100% 일치합니다.

---

## 1. 대칭형 데이터셋 구축과 도메인 숏컷 차단 (`Figure 1 & Figure 7`)

![Dataset composition](figures/fig1_dataset.png)

- **학습·교차검증 데이터 (`48`개 클립, 클래스당 `16`개, `31`개 고유 피험자 그룹)**:
  - **완전 대칭 프레이밍 설계**: 초기 구성에서 `Clap`을 전신 기립 영상(`UTD` + `KTH`)으로만 채웠을 때 모델이 *"손목 높이 `y`가 높으면 무조건 Swipe"*라는 프레이밍 숏컷을 학습해 착석 웹캠 `Clap`에서 `0/9 (0%)`로 붕괴하는 현상을 정량 진단했습니다. 이를 근본 해결하기 위해 `KTH` 흑백 전신 8개를 공개 YouTube 상반신·착석 박수 8명(`wy = -0.81 ~ +0.34`, 전 클립 `100%` 검출)으로 교체하여 **세 클래스 모두 정확히 `전신(UTD 8) + 상반신(웹캠/유튜브 8) = 16개`**의 대칭 구조를 확립했습니다.
- **독립 테스트 데이터 (`24`개 직접 촬영 웹캠 영상, 학습·검증과 완전 분리)**:
  - `2026-12-11` 실내 공간에서 MacBook 웹캠(`1620×1080 → 720p`, `30 fps`, 상반신 프레이밍)으로 직접 촬영.
  - 정면(`front_0` `12`개), 사선 `35°`(`oblique_35` `10`개), 급사선 `55°`(`oblique_55` `2`개) 포함 (`Clap` `9`, `Swipe-Left` `7`, `Swipe-Right` `8`; 전 클립 검출률 `100.0%`).

---

## 2. 제안 모델 아키텍처 및 인과 실험 (`Exp 0 → Exp 11`, `Figure 0, 2~5`)

![Architecture diagram](figures/fig0_architecture.png)
![Causal progression](figures/fig2_progression.png)

모든 실험은 동일 인물(`group_id`)이 학습과 검증에 동시에 들어가지 않는 `StratifiedGroupKFold(5, seed=42)` × `3` seeds 평균 ± 표준편차(마지막 `30` epoch 평가)로 수행했습니다.

1. **`Exp 0 → Exp 1 → Exp 2` (시간축 통일과 상반신 어깨 좌표계)**:
   - `30 Hz` PTS 리샘플링(`Exp 1`)으로 `15/30 fps` 시간 스케일을 `1.0 s`로 통일하자 상반신 클립(`24`개)의 화면 밖 하체 가상 좌표(`23~32`) 노이즈가 노출되어 F1이 `0.854 → 0.729`로 하락했습니다.
   - `Exp 2`(`upper_norm`, 상반신 `12`관절 어깨 중심·어깨너비 스케일·어깨선 `+x` yaw 정렬)로 하체 노이즈를 제거하자 Window Macro-F1이 **`0.729 → 0.898 (+0.169)`**, Clip Acc `95.8%`로 급반등했습니다.
2. **`Exp 3 → Exp 4 → Exp 5` (`GAP`의 순서 소실 진단과 `TPP + 속도 Δp` 해법)**:
   - `1D Temporal CNN(GAP)`(`Exp 3`)은 파라미터를 `4.5×` 줄이고 Train−Val gap을 `0.073 → 0.042`로 낮췄으나 `GAP(1)`이 시간 순서를 지워 `SL→SR` 반전을 유발했습니다.
   - `Temporal Pyramid Pooling (1+2)`(`Exp 4`, `+384` params)이 상반신 클립 정확도를 `87.5% → 91.7%`로 끌어올렸고, 1차 속도 `Δp`(`Exp 5`)가 Window F1을 `0.910`까지 높였습니다.
3. **`Exp 6 → Exp 7 → Exp 8` (양손 미러 스왑과 다중 팽창 `MS-TCN`의 도약)**:
   - 학습 `Swipe`의 100% 왼손(`L_WR`) 편향을 깨기 위해 수평 미러 + 방향 라벨 스왑(`SL↔SR`, `Exp 6`)과 `CosineAnnealingLR`(`Exp 7`)을 도입했으나, 단일 `k=5` 층(`RF=0.30s`)만으로는 양손 2배 분포에서 빠른 박수 충격(`0.1s`)과 긴 스와이프 호흡(`0.43s`)을 동시에 분리하기 어려워 `Smart-TV` 정확도가 `81.2%`에 머물렀습니다.
   - `Exp 8`에서 2번째 합성곱 층을 **4분기 병렬 다중 팽창 `MS-TCN` (`d=1, 2, 4` + `MaxPool` + `Residual`)**으로 교체하자, **파라미터는 `44.5K → 30.4K (-31.6%)`로 줄어들면서 Clip Acc `89.6% → 93.8%`, `Smart-TV` 웹캠 `81.2% → 93.8% (+12.6%p)`, 시드 표준편차 `±0.015 → ±0.003`(5배 감소), 전신=상반신 `95.8%` (`0.0%p` 격차)**를 달성했습니다.
4. **`Exp 9 ~ Exp 11` (가설 검증·기각과 `Label Smoothing` 과신 억제 → `Exp 10` 최종 동결)**:
   - `Exp 9`(수작업 양손 기하 6채널 추가)는 공선성 중복으로 시드 편차가 `±0.003 → ±0.018`로 커져 기각하고 `Exp 8`로 복귀했습니다.
   - `Exp 10`에서 **`label_smoothing=0.05`**를 적용하자 오답 윈도우 과신 비율(`P(p>0.8 | wrong)`)이 `46.2%(Exp 5) / 31.2%(Exp 8) → 28.6%`(오답 평균 확신도 `0.666`)로 감소하며 단일 오답 윈도우의 클립 역전이 억제되어 **Clip Acc `95.8% ± 1.7%`, Window Acc `91.5% ± 0.0%`**, 파라미터 **`30,435`개(Baseline 대비 `12.8×` 축소)**를 달성했습니다.
   - `Exp 11`(`Dropout1d(0.15)` 추가)은 `16`채널 병목 분기를 과소적합시켜 Clip Acc가 `95.8% → 91.0%`로 하락했으므로 기각하고 **`Exp 10`을 최종 동결(`checkpoints/final_model.pth`)**했습니다.

![Calibration and learning curves](figures/fig3_overfitting.png)
![Per-class F1](figures/fig4_per_class_f1.png)
![CV confusion](figures/fig5_cv_confusion.png)

---

## 3. 독립 테스트셋 평가 결과 (`24`개 미학습 직접 촬영 클립, `Figure 6 & Figure 7`)

![Independent test comparison](figures/fig6_test_comparison.png)
![Domain alignment impact](figures/fig7_failure_domain_shift.png)

| 모델 | Test Window Acc | Test Window Macro-F1 | Test Clip Acc | `Clap` (`n=9`) | `Swipe-Left` (`n=7`) | `Swipe-Right` (`n=8`) | `Front 0°` (`n=12`) | `Oblique 35°` (`n=10`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Baseline (`Exp 0`)** | `42.6%` | `0.371` | `50.0%` (`12/24`) | `88.9%` (`8/9`) | `57.1%` (`4/7`) | `0.0%` (`0/8`) | `58.3%` (`7/12`) | `40.0%` (`4/10`) |
| **Final (`Exp 10 MS-TCN`)** | **`83.8%`** (`+41.2%p`) | **`0.839`** (`+0.468`) | **`87.5%`** (`21/24`) | **`100.0%`** (`9/9`) | **`100.0%`** (`7/7`) | **`62.5%`** (`5/8`) | **`91.7%`** (`11/12`) | **`90.0%`** (`9/10`) |

- **착석 웹캠 `Clap` 완벽 일반화 (`9/9 = 100.0%`, 전 클립 `winAcc = 1.00`, 확신도 `85.7~99.2%`)**: 프레이밍 대칭화로 손목 `y` 숏컷이 완전히 해소되었습니다.
- **`Swipe-Left` 전 각도 완벽 인식 (`7/7 = 100.0%`)** 및 **`Oblique 35°` `40% → 90% (+50%p)`**: 어깨선 yaw 회전 정렬의 실전 시점 불변성을 입증했습니다.
- **오른손(`R_WR`) `Swipe-Right` 일반화 (`0/8 → 5/8 = 62.5%`)**: 학습셋에 0건이던 오른손 스와이프를 `Exp 6` 방향 라벨 스왑 미러만으로 `62.5%`까지 복구했습니다.

---

## 4. 잔여 실패 사례 전수 분석 (`3 / 24` 클립, `Figure 8`)

![Failure cases](figures/fig8_handedness_return_stroke.png)

독립 테스트에서 틀린 클립은 전체 `24`개 중 정확히 **`3`개(`test_sr_01_front`, `test_sr_05_oblique`, `test_sr_08_hard_oblique`)**이며, 모두 오른손 반복 `Swipe-Right`에서 물리적 원인이 명확히 분리됩니다.

1. **원인 A — 반복 스와이프의 빠른 복귀 스트로크 역전 (`test_sr_01_front`, `test_sr_05_oblique`)**:
   - 한 클립(`3.7~4.2 s`) 안에서 오른손으로 `Left → Right` 스와이프를 연속 반복할 때, 다음 스와이프를 위해 손을 빠르게 원위치로 되돌리는 **복귀 동작(`Right → Left`, `Δx < 0`)**이 실제 `Swipe-Left`와 동일한 속도 부호를 생성합니다.
   - 특히 `test_sr_05_oblique`는 **6개 윈도우 중 절반(`50%`)을 `Swipe-Right`로 맞췄음에도**, 복귀 윈도우 확률이 근소하게 높아 클립 평균(`48.8%`)에서 역전되었습니다.
2. **원인 B — `55°` 급사선 교차 가림(Cross-Body Self-Occlusion) (`test_sr_08_hard_oblique`)**:
   - 몸을 `55°` 옆으로 돌린 채 오른손이 가슴을 가로질러 스와이프할 때, 카메라 시선(ray) 상에서 움직이는 오른손목(`R_WR`)이 대기 중인 왼손목(`L_WR`) 앞을 스쳐 지나가며 3D 깊이(`z`) 추정 불확실성으로 인해 순간적으로 양손이 마주친(`Clap`) 것과 유사한 궤적이 형성되었습니다(`winAcc = 50%`, 클립 평균 `Clap 48.2%` vs `Swipe-Right 44%`).

---

## 5. 향후 개선 방향 (Future Work)

1. **추론 단계 — 동작 에너지 피크 가중 집계 및 쿨다운(Cooldown) 상태기계**: 실시간 컨트롤러에서는 주 스와이프 직후 `0.6 s` 동안 반대 방향 복귀 모션을 무시하는 **불응기(Refractory Cooldown)** 또는 가속도 프로파일 비대칭 필터를 두면 `test_sr_01`/`05` 유형의 복귀 오작동을 제거할 수 있습니다.
2. **백본 확장 후보 — 이중 해상도 경로 (`Dual-Pathway Pose-SlowFast`)**: 저주파 공간 자세 경로(`15 Hz`)와 고주파 순간 가속도 경로(`30 Hz`)를 분리 융합하면 더 큰 데이터셋에서 주 스와이프(의도적 등속·가속)와 복귀 동작(이완 복귀)의 미세 역학 차이를 정교하게 구분할 수 있습니다.
3. **다중 시점 학습 보강**: 현재 학습셋 `Swipe`는 대부분 정면(`0°`) 위주이므로 `45°~60°` 사선 시점 데이터를 보강하면 `55°` 급사선 교차 가림 시 MediaPipe 깊이 오차에 대한 강건성을 높일 수 있습니다.
