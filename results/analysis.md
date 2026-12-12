# 실험 분석, 개발 경위 및 독립 테스트 실패 고찰 (final-project : motion-cognition inference for touchless media)

본 문서는 비접촉 미디어 제어 환경(`Clap` / `Swipe-Left` / `Swipe-Right`)을 응용 도메인으로 하는 3D 상반신 동작 인지 추론 모델(`MSTemporalPyramidCNN`)의 데이터셋 대칭화 경위, `24`개 고유 인물·세션 그룹 기준 다중 분할 교차검증(`5 Splits × 3 Seeds`, `Exp 0 → Exp 10`), `24`개 직접 촬영 웹캠 테스트셋 평가(`Clip Acc 87.5%`, `McNemar p = 0.004`), 잔여 실패 `3`건 분석 및 연구 한계를 정리합니다. 모든 수치는 [`results/cv_multiseed_splits.json`](cv_multiseed_splits.json), [`results/figures/analysis_numbers.json`](figures/analysis_numbers.json), [`results/test_eval/test_metrics.json`](test_eval/test_metrics.json)과 100% 일치합니다.

---

## 1. 대칭형 데이터셋 구축과 1·2차 동결 경위 (`Figure 1 & Figure 7`)

![Dataset composition](figures/fig1_dataset.png)

- **학습·교차검증 데이터 (`48`개 클립, 클래스당 `16`개, `24`개 고유 인물·세션 그룹)**:
  - 전신 `24`개(`UTD-MHAD` 피험자 `s1~s8`, `8`명 × `3`동작, `15 fps`) + 상반신 `Swipe` `16`개(`Smart-TV Gesture` 동일 촬영 시각 세션 통합 `8`개 그룹, `15 fps`) + 상반신·착석 `Clap` `8`개(공개 YouTube `8`개 독립 채널, `30 fps`).
  - **1·2차 동결 경위 투명 공개**: 초기 1차 동결(`Exp 7`) 당시에는 `Clap` 16개를 전신 기립 영상(`UTD 8 + KTH 8`)으로만 구성했고, 1차 테스트에서 `45.8%(11/24)`, `Clap 0/9(0%)` 실패가 발생했습니다. 원인을 분석한 결과 학습 매니페스트 상에서 `Clap`에만 상반신 샘플이 `0`개여서 화면 구도(손목 높이 `wy`)가 클래스 지름길이 되었음을 확인했고, `KTH` 8개를 공개 YouTube 상반신 박수 8명으로 교체한 뒤 CV 진단 근거로 `Exp 8~10`을 개발해 2차 동결(`Exp 10`, `87.5%`)을 수행했습니다.
- **독립 테스트 데이터 (`24`개 직접 촬영 웹캠 영상, 학습·검증과 사람·장소·세션 분리)**:
  - `2026-12-11` 개인 실내 공간에서 MacBook 웹캠(`30 fps`, 상반신 프레이밍)으로 촬영한 원본 `25`개 `.mov` 중, 첫 모델 평가 **이전** 사전 검수 단계에서 ① 첫 예비 테이크 1건(`12.24 PM.mov`)을 제외하고 ② 전 클립 말미의 트랙패드 녹화 종료 손 뻗기 구간 `0.70 s`를 일괄 절단하여 `24`개 클립(`148`윈도우, 검출률 `100.0%`)으로 확정했습니다 (`Clap 9`, `Swipe-Left 7`, `Swipe-Right 8` / 정면 `0°` `12`, 사선 `35°` `10`, 급사선 `55°` `2`).

---

## 2. 제안 모델 아키텍처 및 다중 분할 인과 실험 (`Exp 0 → Exp 10`, `Figure 0, 2~5`)

![Architecture diagram](figures/fig0_architecture.png)
![Causal progression](figures/fig2_progression.png)

`48`개 소표본(`1 clip = 2.1%p`)에서는 단일 Fold 분할 시드에 따라 클립 정확도가 `±2~4%p` 흔들리므로, 동일 인물·세션(`24`개 `group_id`)이 학습과 검증에 겹치지 않는 `StratifiedGroupKFold(5)`를 **5개 분할 시드(`0~4`) × 3개 모델 시드(`0~2`, 실험당 75회 독립 학습)**로 반복 평균하여 평가했습니다.

1. **`Exp 0`의 CV 착시(출처·FPS 지름길)와 `Exp 1 → Exp 2` 공간 정규화**:
   - `Exp 0`(`raw` fps, `97`윈도우)은 상반신 `30 fps` 소스가 YouTube `Clap`뿐이고 상반신 `15 fps` 소스가 Smart-TV `Swipe`뿐인 출처·FPS 교란을 지름길로 활용해 CV에서는 `92.1% ± 2.7%`(오답 과신 `63.3%`)로 높게 보이지만, `30 Hz` `189`윈도우 체인과 윈도우 기준이 달라 직접 비교할 수 없으며 실제 `30 fps` 웹캠 테스트에서는 윈도우의 `74.3%(110/148)`를 `Clap`으로 오판하며 `50.0%`로 무너집니다.
   - `Exp 1`(`30 Hz` PTS 리샘플링, `189`윈도우)로 FPS 지름길을 제거하고 `1.0 s` 윈도우로 세분화하자 화면 밖 하체(`23~32`) 가상 노이즈가 드러나며 Clip Acc가 `83.1%`(Win F1 `0.790`)가 되었고, `Exp 2`(`upper_norm`, 상반신 `12`관절 어깨 중심·스케일·yaw 정렬)로 하체를 제거하자 5개 분할 모두 반등하며 **`83.1% → 95.7%` (Win F1 `0.790 → 0.909`)**로 급상승했습니다.
2. **`Exp 3 → Exp 4 → Exp 5` (이동 불변 1D CNN과 `TPP + 속도 Δp`)**:
   - `ActionMLP`(`146.8K`, 프레임 고정 가중치·과신 `43.4%`)를 이동 불변 `1D CNN + GAP`(`Exp 3`, `32.6K`)으로 바꾸자 `GAP(1)`의 시간 순서 소실로 Clip Acc가 `86.5%`였으나, 전반·후반 순서를 보존하는 `Temporal Pyramid Pooling (1+2)`(`Exp 4`)가 5-분할 평균 Clip Acc를 **`86.5% → 89.4% (+2.9%p)`**(Win F1 `0.859 → 0.873`)로 끌어올렸고, `Exp 5`(`upper_vel 30×72`)가 순간 이동 속도 부호(`Δx`)를 직접 부여했습니다.
3. **`Exp 6 → Exp 7 → Exp 8` (양손 미러 스왑과 4분기 `MS-TCN`)**:
   - 학습 `Swipe` 32개 전수가 왼손(`L_WR`)뿐이라 `Exp 0~5`는 모두 오른손(`R_WR`) 움직임을 `Clap`으로 오판(`테스트 SR 0/8`)했으나, 학습 Fold 한정 수평 미러 + `SL↔SR` 라벨 스왑(`Exp 6`) 도입으로 양손 불변성을 확보하며 다중 분할 CV도 `Win F1 0.872 → 0.886`, `Clip 89.2% → 90.4%`로 상승했습니다.
   - 이어 `CosineAnnealingLR`(`Exp 7`)로 과신을 `42.8% → 34.7%`로 낮추고, **4분기 다중 팽창 `MS-TCN`(`Exp 8`, `d=1,2,4 + MaxPool + Residual`)**으로 교체해 **파라미터를 `44.5K → 30.4K (-31.6%)`로 줄이면서도** 짧은 박수 충돌(`0.1s`)과 긴 스와이프(`0.43s`)를 동시에 포착했습니다(`Clip 90.6%`, `Win F1 0.893`).
4. **`Exp 9` 기각과 `Exp 10` (`Label Smoothing 0.05`) 과신 억제 → 최종 동결**:
   - 수작업 양손 기하 6채널(`Exp 9`)은 다중공선성으로 Win F1이 `0.893 → 0.884`로 떨어지고 과신이 `37.5%`로 악화되어 기각했습니다.
   - `Exp 10`에서 `label_smoothing=0.05`를 적용하자 **오답 윈도우 과신율 `P(p>0.8|wrong)`이 `46.3%(Exp 5) / 34.6%(Exp 8) → 26.1% ± 3.1%`(오답 평균 확신도 `0.666`, 전 CNN 중 최저)**로 억제되며 단일 오답 윈도우의 클립 역전을 방지했고, **CNN 최고 다중 분할 Clip Acc `91.0% ± 3.7%` (`30,435` params, Baseline 대비 `12.8×` 경량화)**로 최종 동결(`final_model.pth`)했습니다.

![Calibration and learning curves](figures/fig3_overfitting.png)
![Per-class F1](figures/fig4_per_class_f1.png)
![CV confusion](figures/fig5_cv_confusion.png)

---

## 3. 독립 테스트셋 평가 결과 (`24`개 직접 촬영 클립, `Figure 6 & Figure 7`)

![Independent test comparison](figures/fig6_test_comparison.png)
![Domain alignment impact](figures/fig7_failure_domain_shift.png)

| 모델 | Test Window Acc | Test Window Macro-F1 | Test Clip Acc (95% CI) | `Clap` (`n=9`) | `Swipe-Left` (`n=7`) | `Swipe-Right` (`n=8`) | `Front 0°` (`n=12`) | `Oblique 35°` (`n=10`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Baseline (`Exp 0`)** | `42.6%` (`63/148`) | `0.371` | `50.0%` (`12/24`) | `88.9%` (`8/9`) | `57.1%` (`4/7`) | `0.0%` (`0/8`) | `58.3%` (`7/12`) | `40.0%` (`4/10`) |
| **Final (`Exp 10 MS-TCN`)** | **`83.8%`** (`+41.2%p`) | **`0.839`** (`+0.468`) | **`87.5%`** (`21/24`, `69~96%`) | **`100.0%`** (`9/9`) | **`100.0%`** (`7/7`) | **`62.5%`** (`5/8`) | **`91.7%`** (`+33.3%p`) | **`90.0%`** (`+50.0%p`) |

- **통계적 유의성**: `24`개 클립 중 `9`개가 오답에서 정답으로 개선되었고 정답에서 오답으로 악화된 클립은 `0`개입니다 (**McNemar exact test `p = 0.004`**).
- **Baseline 붕괴의 복합 원인과 누적 개선 효과**:
  - Baseline(`Exp 0`)이 `Swipe-Right 0/8`을 포함해 전체 테스트 윈도우 `148`개 중 `110`개(`74.3%`)를 `Clap`으로 판정한 것은 **① `raw` 상태에서의 FPS·출처 지름길(`30 fps` 입력이 학습셋의 유일한 `30 fps` 소스인 YouTube `Clap`으로 편향)**과 **② 학습 `Swipe` 32개 전수가 왼손(`L_WR`)뿐이라 오른손(`R_WR`) 움직임이 `Clap`으로 매핑되는 주 사용 손 편향(`Exp 1~5`에서도 미러 전까지 `SR=0/8` 유지, `Exp 6` 미러 도입 시 즉시 해소)**이 중첩된 결과입니다.
  - 정면 `+33.3%p`(`58.3% → 91.7%`) 및 사선 `35°` `+50.0%p`(`40.0% → 90.0%`) 향상은 단일 기법 하나가 아니라 `30 Hz` 통일, 상반신 어깨 정규화·yaw 정렬, 양손 미러 스왑, `MS-TCN`, `Label Smoothing`의 **누적 결합 효과**입니다.

---

## 4. 잔여 실패 사례 전수 분석 (`3 / 24` 클립, `Figure 8`) 및 한계·향후 과제

![Failure cases](figures/fig8_handedness_return_stroke.png)

1. **원인 A — 반복 스와이프의 빠른 복귀 스트로크 역전 (`test_sr_01_front`, `test_sr_05_oblique`)**: 단일 스트로크만 담긴 공개 학습 클립과 달리 연속 반복 촬영된 테스트 클립에서는 손을 원위치로 되돌리는 복귀 구간(`Δx < 0`)이 `Swipe-Left`와 동일한 속도 부호를 만들며, 동일 가중 평균 집계에서 경합 역전을 일으켰습니다(`test_sr_05` `winAcc = 50%`, `48.8%` vs `44.1%`).
2. **원인 B — `55°` 급사선 사례에서의 몸통 교차 자기 가림 관찰 (`test_sr_08_hard_oblique`)**: `55°` 영상은 `2`개뿐(`SL` 성공, `SR` 실패)이므로 통계적 임계각 확정보다는 **사례 관찰**에 해당합니다. 급사선에서 오른손이 가슴 앞을 가로지를 때 카메라 시선상 대기 중인 왼손목과 겹치며 단안 깊이(`z`) 불확실성으로 `Clap 48.2%`(`winAcc = 50%`) 경합이 나타났습니다.
3. **연구의 한계(Limitations)**: ① 1차 동결(`45.8%`) 실패 관찰 후 학습 `Clap` 프레이밍 불균형을 교정해 2차 동결(`87.5%`)을 평가했으므로 완전한 1회 맹검 테스트가 아님, ② `48`개 소표본 CV의 분할 변동성(`±2~4%p`) 및 상반신 출처·FPS 교란(YouTube `30 fps` vs Smart-TV `15 fps`), ③ 독립 테스트셋이 1인 피험자 `24`클립 규모라는 점.
4. **향후 개선 방향**: ① 주 스와이프 직후 `0.6 s` 반대 방향 복귀를 무시하는 **불응기 쿨다운(Cooldown) 상태기계** 및 운동에너지 가중 집계, ② `Idle` 클래스와 확신도 보류 임계값(`τ = 0.70`) 도입, ③ 완전 미참조 다인·다각도 신규 테스트 세션 수집 및 `Dual-Pathway Pose-SlowFast` 확장.
