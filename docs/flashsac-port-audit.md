# FlashSAC 이식 감사 — 2026-12-01

검사 대상은 ULTRA의 `ultra/learning/flashsac_finetune.py`,
`flashsac_cycle.py`, `ultra/run_flashsac_finetune.py`이다. 비교 기준은 같은
서버의 `/shared/work/haechan/TEACH/active_adaptation/learning/flashsac/` 아래
`dagger_cosil_joint_flashsac_vel_finetune.py`, `flashsac_vel.py`,
`flashsac_vel_flat.py`, `flashsac_upstream/`의 현재 파일이다.
TEACH 파일은 수정하지 않았다.

**기존 ULTRA 이식본은 FlashSAC 네트워크 파일은 정확히 복사했지만,
critic 입력 인코더와 학습 규칙에는 중요한 누락·변경이 있었다.**
아래 수정으로 SAC 핵심 업데이트와 critic 본체를 맞췄다. 추가 요청에 따라
critic 입력도 기존 ULTRA PPO의 privileged 5790차원으로 변경했다(v4).
관측 내용, perception, teacher transfer까지 TEACH와 동일한 알고리즘이라는 뜻은 아니다.

## 현재 기본값 — compact critic v5

### 비교 조건: 기존 reward 유지 — 2026-12-02

사용자 요청에 따라 추가 목표 실패 penalty를 전부 철회했다. SmoothRewards와
V3 RL task의 reward 호출은 변경 전 동작으로 복구했다. 기존의 넘어짐/종료
penalty는 유지하고, 목표 실패만으로 추가 reward/penalty를 주지 않는다.
향후 진단과 학습 비교는 기존 환경 reward를 그대로 사용한다. BN 진단의
추가 penalty/가상 reward 경로도 제거했다.

### BN 구조와 업데이트 시간척도 재검사 — 2026-12-02

현재 코드/중단한 실행의 설정은 hidden_dim=512, blocks=2, critic의 두
branch=512, temperature LR=1e-3→1e-4, snapshot min/max=2000/4000이다.
아래의 초기 이식/5배 temperature 비교 기록은 당시 설정의 이력이다.

현재 actor는 body 1012 + cached latent 64 → input BN → unit linear 512 →
residual block 2개(각 512→2048→512) → RMSNorm → mean/std 각 29이다.
Critic 각 Q는 상태 2714(1218+1496) → state BN → unit linear 512 → ReLU,
행동 29 → unit linear 512 → ReLU를 합친 뒤, fusion BN → unit linear
1024→512 → 동일한 residual block 2개 → RMSNorm → 101 bins를 사용한다.
두 Q의 파라미터/BN 통계는 서로 독립이다. 상태와 행동의 차원 수 불균형을
완화하는 이 branch 구조는 TEACH의 EncoderDoubleCritic과 같다.

| 호출 | BN 통계 | 비교 결과 |
|---|---|---|
| rollout actor / TD next actor | running | TEACH와 동일 |
| actor 학습 forward | current+next batch | TEACH와 동일 |
| actor loss의 critic | running, critic weights 고정 | TEACH와 동일 |
| online critic 학습 / target critic | current+next 및 replay action+next policy action의 batch | TEACH와 동일 |

Target은 자체 batch 통계를 사용한다. Online critic running buffers를 target에
복사하는 방식으로 고치거나, actor loss의 critic을 단순 training=True로
바꾸는 것은 원본 동작의 복구가 아니다. 후자는 BN의 모집단과 sample 간
gradient coupling까지 바꾼다. 전체 BN→LayerNorm 교체도 별도 알고리즘 실험이다.

TEACH의 현재 기본값과 현재 ULTRA 설정은 sample reuse는 같지만 시간척도가 다르다.

| 설정 | TEACH joint 기본값 | 현재 ULTRA |
|---|---:|---:|
| num_envs / batch | 4096 / 2048 | 8192 / 16384 |
| critic updates / vector step | 8 | 2 |
| actor update period / updates per vector step | 2 / 4 | 1 / 2 |
| critic sample reuse (updates × batch / envs) | 4 | 4 |
| BN momentum | 0.01 | 0.01 |
| critic BN 반감기 (vector steps) | 8.62 | 34.48 |

BN은 batch 크기가 커져도 forward당 한 번 갱신된다. 초기 통계의 잔여 비율은
`(1-momentum)^updates`다. 학습 시작 직후 step 300 checkpoint에는 critic update가
102회뿐이므로 초기 통계가 35.9% 남는다. Step 2700은 4902 updates로 이 초기
잔여분이 사실상 사라진 상태이며, 그때의 BN 차이를 초기화 탓으로만 설명할 수 없다.
중단 시점까지 snapshot generation도 0이고 masking curriculum 변경 시작 전이므로,
이번 실행의 저성능을 snapshot 교체나 mask curriculum 전환 탓으로 돌릴 근거는 없다.

Critic BN momentum 0.0394(약 0.04)는 **vector step 기준** 기존 반감기를
맞추는 비교 후보다: `1-(1-0.01)^(8/2)`. 전체 수집 transition 기준을 맞추면
env 수의 차이까지 포함하여 0.0773이며, 둘은 서로 다른 기준이다. 이것이
0.01이 버그이거나 0.04가 최적이라는 뜻은 아니다. Representation 변화는
optimizer update 횟수에도 의존하므로 실제 replay에서 측정하고 성능으로 검증해야 한다.
현재 기본값과 학습식은 변경하지 않았다.

Checkpoint의 fusion BN scale을 포함한 첫 linear 가중치 에너지 중 action
branch 비중은 초기 50.04%→step 2700의 40.88%였다. Actor의 latent 비중은
5.96%→8.62%였다. 이 값은 관측의 실제 중요도나 return 기여도가 아니지만,
차원 수 때문에 action/latent branch 가중치가 거의 사라졌다는 증거는 없다.

재시작 시 `--bn-diagnostics-every 100`을 붙이면 마지막 실제 학습 minibatch로
critic Q의 running/batch 차이, actor mean/std 차이, 각 BN의 평균 이동과
표준편차 비율을 측정한다. 새 rollout으로 대체하거나 replay를 추가 sampling하지
않으며, 네트워크 복사본과 보호된 RNG를 사용한다. 원본 파라미터/통계뿐 아니라
다음 optimizer update 결과까지 동일한지 회귀 검사했다. 기본값 0은 비활성이다.
학습을 자동 시작하거나 BN 재보정 결과를 학습 checkpoint에 적용하지 않는다.

해석 시 TD target 자체가 batch-stat critic으로 계산된 bootstrap 값이라는 점에
주의한다. 재보정 후 이 target과의 오차 감소만으로 실제 Q 정확도/return 개선을
입증할 수 없다. 실제 training replay의 지속적인 차이와 고정 reward의 평가
성과를 함께 비교해야 한다.

### 원래 reward, 512 env / batch 16384 검증 결과

Physical GPU 2에서 step_00002700, seed 0, stochastic rollout 400 steps를
검사했다. 총 204800 transitions, 완료 episode 1316개, 평균 return -64.9476,
길이 131.6786이었다. 모델 가중치는 고정했고 optimizer update는 없다.
384개 환경에서 복사본 BN 통계를 보정하고 별도 128개 환경, 고정한 4개
minibatch(각 16384)와 TD target으로 평가했다. 과거 학습 replay는 저장되어
있지 않아 이 결과는 그 학습 분포에서의 오류 검증이 아니다.

| 복사본의 BN buffer만 변경 (500회 calibration) | 고정 TD target MAE | 후보 4개 중 Q 최상위 행동 변경률 |
|---|---:|---:|
| 원본 통계 | 0.31951 | 0% |
| 첫 state input BN만 | 0.14105 | 24.11% |
| fusion의 state 부분만 | 0.29617 | 10.55% |
| fusion의 action 부분만 | 0.31875 | 15.59% |
| residual block BN만 | 0.32647 | 8.34% |
| 전체 BN | 0.13129 | 27.24% |

이번 Q 차이에는 첫 state input BN의 영향이 가장 컸다. Action 쪽 fusion
통계의 이동은 컸지만 그것만 교체해도 TD MAE는 거의 변하지 않았다. 따라서
state/action 균형 구조가 잘못됐다고 단정하거나 action BN만 고치는 접근은
근거가 부족하다. 부분 통계 교체는 영향 분리 실험이며 배포할 모델이 아니다.

별도 16384-row batch의 actor mean action(tanh 후)은 같은 입력을 running/batch
통계로 처리할 때 MAE 0.27686이었다(행동 범위 -1~1). 같은 noise를 사용한
sampled action MAE도 0.27647, pre-tanh std 평균은 0.27149 / 0.35308이었다.
Critic만이 아니라 actor의 학습/실행 경로 차이도 실제 replay에서 함께 측정해야
한다. 여기서도 batch 통계 쪽 행동이 더 좋다는 것은 검증하지 않았다.

실제 replay에서도 지속적인 차이가 확인되는 경우, critic **state input BN**
momentum 0.01 대 약 0.04의 단일 변경 → actor 입력 통계 차이 재평가를 권한다.
실제 replay에서 차이가 작다면 새 rollout의 분포 변화와 분리해야 하며,
이 calibration 결과를 곧바로 원인 규명이나 수정 근거로 사용하면 안 된다.
Actor의 기준 업데이트 수는 4→2/vector step이므로 vector-step 반감기를
맞추는 값은 0.0199이지 critic과 같은 0.0394가 아니다. 필요하면 이것을
별도 실험으로 분리한다. 이 수치들은 비교 후보이며 기본값으로 적용하지 않았다.
Reward, architecture, replay 10M, starts 2M, env 8192, batch 16384,
temperature LR 등 다른 조건을 고정하고, 최종 판단은 같은 reward의 성능으로 한다.

실행 결과: `logs/flashsac_bn_structure_original_reward_gpu2.json`.
전체 검사 102 passed + 7 subtests passed; RNG 보호 조정 후 진단 2개 검사도
통과했다. 검증 프로세스는 정상 종료했고 학습은 재시작하지 않았다.

### 실제 학습 replay에서의 짧은 A/B 실험 — 2026-12-02

사용자 요청에 따라 **물리 GPU 2만** 사용하여 두 실행을 순차 수행했다.
원본 step 2700 checkpoint에서 각각 350 vector steps를 진행해 step 3050에
정상 종료했다. Replay가 저장되지 않아 각각 2M valid rows까지 재수집했고,
두 실행 모두 그 뒤 **206회 SAC update**를 수행했다. 요청한 replay 10M,
num_envs=8192, batch=16384, prior 16-step/4-epoch 일정, reward, temperature,
네트워크 폭/깊이는 유지했다. `--stop-after-steps 350`을 사용하여 원래
100M-frame LR 예산을 짧은 실험 길이로 바꾸지 않았다.

단일 변경은 **online critic.state_norm.momentum 0.01 대 0.04**다.
Actor, target critic, fusion/residual BN의 momentum은 0.01 그대로다.
비교군용 초기 checkpoint는 원본을 복사해 momentum 설정만 바꿨으며,
원래 가중치·buffers·optimizer·스케줄·카운터·snapshot이 모두 동일한지
tensor 단위로 확인했다. Seed 0의 학습 전 수집 구간은 완료 episode 11461개,
평균 return -63.9968481554, episode length 127.1608062124로 **완전히 동일**했다.
로그에 기록된 보상 합계·episode 수·목표 거리의 두 실행 간 최대 차이는 0이었다.

다음 값은 새 rollout calibration이 아니라 **실제 SAC에 사용한 replay batch**에서
측정한 것이다. Q MAE는 running-stat / batch-stat forward 사이의 차이이며,
ground-truth Q 오차나 TD 오차를 의미하지 않는다.

| 추가 SAC updates | Critic Q 차이: 0.01 | Critic Q 차이: 0.04 | Actor 행동 차이: 0.01 | Actor 행동 차이: 0.04 |
|---:|---:|---:|---:|---:|
| 6 | 0.21796 | 0.19428 | 0.20620 | 0.20617 |
| 56 | 0.16982 | 0.07646 | 0.15469 | 0.16006 |
| 106 | 0.08697 | 0.03224 | 0.09670 | 0.09842 |
| 156 | 0.04250 | 0.02930 | 0.08302 | 0.08437 |
| 206 | 0.03816 | 0.02469 | 0.07875 | 0.07879 |

기본값 0.01에서도 critic 차이는 약 82.5% 감소했다. 0.04는 초기 통계 적응을
가속했고 마지막 critic 차이도 약 35.3% 작았지만, actor 차이는 개선하지 못했다.
Actor 첫 입력 BN만 바꿨을 때 마지막 행동 차이는 각각 0.01306 / 0.01416으로,
전체 경로의 약 0.079와 구별해야 한다. Actor 입력 BN만 더 빠르게 갱신하면
전체 문제가 해결된다는 근거는 없다.

학습 구간의 완료 episode 수로 가중한 return은 0.01에서 -69.1043,
0.04에서 -68.7847이었다. 100 updates 이후 구간은 각각 -73.7012 / -74.4799로,
이 짧은 학습 지표에서 뚜렷한 성능 개선은 확인되지 않았다. 학습 중 episode에는
변경 전후 정책이 섞이므로 마지막 checkpoint의 고정 정책 평가도 별도로 수행했다.

고정 정책 평가는 각각 별도 프로세스에서 seed 0, 512 env × 400 steps,
stochastic action, 기존 reward로 수행했다. 추가 optimizer update는 없다.

| 고정 정책 평가 | momentum 0.01 | momentum 0.04 |
|---|---:|---:|
| 완료 episode 수 | 1489 | 1508 |
| 평균 episode return | -63.4136 | -60.5581 |
| 평균 episode 길이 | 113.3895 | 112.1280 |
| 전체 step당 raw reward | -0.53058 | -0.51245 |
| 물체 목표 거리 | 0.80621 | 0.79685 |
| Root 목표 거리 | 0.82128 | 0.80314 |
| 순간 goal success 비율 | 0.18652% | 0.24609% |
| 목표 도달 보상 발생 건수 | 1 | 1 |

이번 고정 평가에서 0.04의 return은 2.86 높았고, step당 reward도 0.0181
높았다. 거리도 소폭 작았으나 goal completion 보상 발생은 두 쪽 모두 1건이었다.
**입력 BN 추적 속도 개선과 소폭의 평가 개선은 확인했지만, BN momentum만으로
기존 학습 실패가 해결되었다고 판단할 근거는 없다.** 원래 replay를 보존한
연속 실행이 아니라 refill한 resume이며, 한 seed의 206-update 실험이므로
통계적 유의성·처음부터 새로 학습할 때의 효과·장기 수렴을 주장하지 않는다.
0.04는 다음 비교에 사용할 근거가 생긴 후보이며 기본값은 0.01로 유지했다.
Actor는 입력 BN 하나의 효과와 전체 BN 경로의 차이가 다르므로 함께 임의로
바꾸지 않았고, 그 결과도 위 표에 별도로 기록했다.

`eval_control_stochastic.json` / `eval_candidate_stochastic.json`에 고정 정책
결과가 있다. 이 파일들의 fresh-rollout BN 수치는 실제 training replay의
증거로 사용하지 않았으며, 위 replay 표는 training metrics.jsonl에서 추출했다.
두 학습과 두 평가 프로세스 모두 정상 종료했고, 종료 확인 시 GPU 2는 2 MiB,
utilization 0%였다. 다른 GPU에 이 실험 프로세스를 할당하지 않았다.

실험 파일은 `output/flashsac_bn_short_20261202_gpu2_n_37woac/`에 있다.
`manifest.json`은 설정과 provenance, `initial_checkpoint_integrity.json`과
`warmup_integrity.json`은 시작 상태/수집 중 무변경 검사,
`summary.json`은 원본 로그에서 재계산한 집계다. `analyze.py`로 재생성할 수 있다.
`bn_comparison.png`/`.pdf`는 실제 replay 측정 그래프다.

새 옵션 `--critic-state-bn-momentum`의 기본값은 **0.01**이다. 오래된 checkpoint의
누락된 값도 0.01로 해석하여 원래 동작을 유지하고, 다른 momentum으로 exact
resume하는 것은 거부한다. 실험용 복사본을 명시적으로 만들어 비교했다.
회귀 검사는 **105 passed + 7 subtests passed**였다.

### 추가 원인 분리: 목표 경로, 탐색, actor BN — 2026-12-02

`output/flashsac_cause_audit_20261202_gpu2/`에 후속 검증을 저장했다.
앞선 momentum 0.04 실행의 step 3050을 공통 기준으로 사용했다. 모든
simulator의 CUDA 계산은 physical GPU 2에서 실행했고, 기존 reward/penalty, 환경 설정과
네트워크 가중치를 유지했다. `observations.pth`는 고정 정책 rollout의 일부
관측과 transition을 CPU에 저장한 진단 표본이며, 원래 학습 replay가 아니다.

실제 관측 3200개에서 visible root/object goal을 각각 0.4만큼 바꾸었을 때
latent 변화의 평균 절댓값은 0.364 / 0.432, tanh 후 mean action 변화는
0.0285 / 0.0379였다. 같은 변경을 hidden goal에 적용한 결과는 정확히 0이었다.
따라서 목표 정보가 prior/actor에 전달되지 않거나 mask 순서가 틀렸다는
가설은 이 검사에서 지지되지 않았다. FP16 저장 후 prior latent 재계산의
평균 차이는 0.000592였고, 연속 transition의 next/current state 차이는
약 1e-8이었다. 최초 진단의 `executed_action_max_error`는 action delay 이전
명령과 지연 후 실행을 비교한 값이었다. 환경의 `common_step_counter`는
처음부터 320000이므로 0~1 step action delay가 활성화되어 있다. Replay에는
환경에 보낸 **명령**을 저장하는 것이 맞으며, 이를 지연 후 행동으로 바꾸지 않았다.
후속 진단은 clipping과 delay 적용 이후의 일치 여부를 따로 기록한다.

이 표본의 실행 경로 entropy는 -14.31, 목표는 -28.68이었다. 실제 training
forward의 entropy도 -15.26이었다. Actor의 entropy gradient norm은 Q 항의
70.3%, 두 gradient의 cosine은 -0.639였다. 이는 entropy 항이 상당히 작용하고
있음을 보여 주지만, 그 자체로 temperature 설정이 실패의 유일한 원인이라는
증거는 아니다. 같은 mean/std에서 목표 entropy에 맞는 global std 배율을
수치적으로 구한 값은 0.5833이었다.

각 정책을 seed 0, 512 env × 400 steps로 평가한 결과:

| 평가 조건 | 기준 | std × 0.5833만 | actor BN 통계만 교체 |
|---|---:|---:|---:|
| step당 raw reward | -0.51245 | -0.43439 | -0.70801 |
| episode return | -60.5581 | -57.3438 | -47.9841 |
| episode 길이 | 112.128 | 123.137 | 64.283 |
| 넘어짐 비율/step | 0.48242% | 0.38623% | 1.28906% |
| object 목표 거리 | 0.79685 | 0.83374 | 0.78878 |
| root 목표 거리 | 0.80314 | 0.82262 | 0.73314 |
| goal bonus 발생 수 | 1 | 2 | 0 |

Std 축소는 보상/생존을 개선했으나 거리 개선은 아니었다. Actor BN 교체는
24개 환경 trajectory로 BN buffers만 보정하고 8개를 별도 확인에 사용했다.
Mean action은 held-out 표본에서 평균 0.1312 바뀌었다. 실제 rollout에서는
훨씬 일찍 넘어져 episode return이 덜 음수가 된 것이므로 **성능 개선으로
해석하면 안 된다**. Step당 reward와 생존 모두 악화되어 이 교체는 채택하지
않았다. 학습 시 std를 임의로 곱하는 변경도 적용하지 않았다.

추가 비교는 앞선 BN 0.04 학습과 동일한 step 2700 checkpoint/seed/학습
일정에서 temperature LR만 1e-3→1e-2, 종료 LR 1e-4→1e-3으로 바꾼
350-vector-step 실행이다. Replay refill 뒤 SAC 206 updates를 완료했다.
모든 tensor, optimizer moment, counter는 동일하고 alpha optimizer와
scheduler의 LR만 함께 변경했음을 `temperature_fork_integrity.json`으로
검사했다. Reward, actor/critic LR, 목표 entropy, actor BN은 그대로다.

새 실행과 이전 실행은 초기 15 vector steps 뒤 미세한 수치 차이가 누적되어
warmup trajectory가 bit-identical하지 않았다. Warmup 완료 episode 수는
둘 다 11461, 평균 return은 -63.9968 / -64.1361, 평균 길이는
127.1608 / 126.8738이었다. Warmup 중 actor decoder/critic/target/snapshot,
alpha와 SAC counter/scheduler가 그대로인지 checkpoint로 확인했다.
따라서 같은 시작 tensor/seed/조건의 비교이지만 replay 표본까지 동일한
쌍이라고 주장하지 않는다.

| 206 updates 후 | temperature LR 1e-3 | temperature LR 1e-2 |
|---|---:|---:|
| alpha | 0.00084943 | 0.00058743 |
| training entropy (목표 -28.6812) | -14.3660 | -18.9021 |
| 학습 구간 완료 episode return | -68.7847 | -70.2360 |
| seed 0 고정 정책 step당 reward | -0.51245 | -0.46387 |
| seed 0 고정 정책 episode return | -60.5581 | -56.8436 |
| seed 0 고정 정책 episode 길이 | 112.1280 | 118.7976 |
| seed 0 고정 정책 std 평균 | 0.29979 | 0.23606 |
| seed 0 넘어짐 비율/step | 0.48242% | 0.43994% |

학습 구간 return은 조금 나빴지만 마지막 정책 평가의 보상/생존은 개선됐다.
보상 항목 합계도 raw reward와 일치했다. 개선은 주로 기존 dof_vel
penalty +0.02666, ang_vel +0.01813, delta_dof_vel +0.01527,
torque 변화 +0.01049에서 나왔으며, goal reward는 0.48701→0.46242로
감소했다. 따라서 **탐색 노이즈에 따른 움직임 비용 감소**와 **목표 추종
성능 회복**을 구별해야 한다. Bonus 발생은 1→4건으로 너무 적어 성공률
회복의 증거로 삼지 않았다.

평가 seed 1에서도 step당 reward -0.49695→-0.46038, episode 길이
109.845→118.424, 넘어짐 0.49707%→0.43750%로 같은 방향이었다.
두 seed의 동일 frame 수 평균은 reward **-0.50470→-0.46212**, 넘어짐
**0.48975%→0.43872%**, std **0.29965→0.23672**다. 각 seed의
step당 reward가 좋아지고 넘어짐이 감소한 것을 채택 근거로 삼았다.
학습 seed는 하나이고 SAC 206회만 비교했으므로 여러 seed의 독립 학습이나
장기 수렴을 검증한 것은 아니다. 평균 object/root 목표 거리는 각각
0.79813/0.80257→0.83855/0.83278로 커졌으며, **PPO 수준의 목표 수행
성능을 회복했다고 주장하지 않는다**. 현재 확인한 원인은 선택한 entropy
목표보다 높은 탐색이 유지되어 기존 움직임 비용이 커지는 부분이다.

채택한 **이번 재개 설정**은 temperature LR 1e-2→1e-3, online critic
state-input BN momentum 0.04다. Actor BN 통계/구조, target tau=0.01,
목표 sigma=0.09, 보상, env 8192 / batch 16384, replay max 10M / starts 2M,
prior/SAC update 횟수는 유지했다. 검증한 temperature trial의 step 3050
checkpoint(총 SAC 5108 updates)에서 이어서 학습한다. 처음부터 새 actor를
초기화한 실행의 최적 기본값으로 일반화하지 않고 재개 명령에 옵션을 명시했다.

첫 재개는 2026-12-02 03:09:46 KST, PID 882423이었다. Warmup 중 전체
`nvidia-smi` 표를 추가 확인하니 GPU 2의 계산/그래픽 컨텍스트 외에 GPU 0의
8 MiB 그래픽 보조 컨텍스트가 발견되어 이 프로세스를 종료했다. 앞선 검증의
compute-apps 조회만으로는 그래픽 장치까지 GPU 2에 한정됐다고 확인할 수 없었다.
Renderer 장치 지정만으로는 이 보조 컨텍스트가 없어지지 않았다.
CUDA 장치 제한과 Vulkan 장치 선택이 다르다는 점은
[NVIDIA의 GPU 선택 안내](https://docs.omniverse.nvidia.com/dev-guide/latest/linux-troubleshooting.html#q9-how-to-specify-what-gpus-to-run-omniverse-apps-on)에도 설명돼 있다.

이번 재개 명령 `output/flashsac_cause_audit_20261202_gpu2/restart_training.sh`는
동일 디렉터리의 `limit_gpu_devices.py`를 통해 해당 프로세스와 자식에게만
Landlock 제한을 적용한다. 다른 NVIDIA/DRM 장치 파일의 read/write open을
차단하고 GPU 2의 UUID로 CUDA를 지정한다. 시스템 장치 권한이나 다른
프로세스는 변경하지 않는다. 실제 open 검사는 0/1/3 denied, 2 allowed였고,
Isaac Sim 초기화 probe에서 외부 호스트의 `nvidia-smi -q -x`로 계산/그래픽
컨텍스트가 모두 GPU 2에만 있음을 확인했다. 초기화 오류도 없었다.
증거는 `graphics_device_probe_landlock{,_host}.json`과 `.log`에 저장했다.

상태, 최종 PID, 로그와 run directory는 `restarted_training.json`에 기록한다.
Replay는 checkpoint에 저장되지 않으므로 2M valid rows를 다시 모은 후 SAC가
재개된다. GPU 제한용 launcher는 이 호스트의 GPU 2 UUID/PCI 주소를 명시하며,
다른 호스트에 그대로 적용하는 범용 launcher는 아니다.

최종 재개는 **2026-12-02 03:31:49 KST, PID 1723568**이다.
학습 출력은 `output/finetune_flashsac_vae13000/20261202_033742_179782`,
로그는 `logs/finetune_flashsac_vae13000_gpu2_restart_20261202_033149.log`다.
`check_restart.py`가 host의 전체 compute/graphics 할당, 실행 옵션,
유한한 학습 지표와 SAC counter 증가를 검사하고 `restart_monitor.jsonl`에
확인 시점별 상태를 저장한다.
장치 제한 전후, 같은 checkpoint/seed로 시작한 replay refill의 공통 로그
9개(step 3060~3140)는 모든 공통 지표가 정확히 같았다. 전체 trajectory의
동일성을 증명하는 검사는 아니며, 결과는 `device_guard_rollout_parity.json`이다.

**03:50:02 KST에 실제 SAC 재개를 확인했다.** Global step 3300,
curriculum epoch 207, replay valid rows 2,018,502에서 SAC counter가
복원값 5108에서 5114로 증가했다. Alpha=0.00058136,
실제 cosine LR=0.00908928, entropy=-18.8614, 목표=-28.6812였다.
Critic loss=3.70068, batch Q=0.12391, TD target 평균=0.15870,
target edge mass=0.00006921로 새 로그도 모두 유한했다. Host의 전체
compute/graphics 조회에서 해당 PID는 GPU 2에만 있었고, 학습을 계속 실행했다.

별도 CPU probe에서는 같은 current/next batch statistics로 online/target
critic을 비교했다. Bootstrap에 들어가는 target-minus-online 차이는
평균 +0.02287, reward와 bootstrap entropy 비용의 합은 -0.02681이었다.
이는 target 추적 지연을 수치화한 값이며 Q의 정답 오차는 아니다. Tau 변경의
성능 효과는 검증하지 않았으므로 이번 temperature 비교에서는 tau=0.01을 유지했다.

`ultra/diagnose_flashsac.py`에 seed, bounded CPU capture와 평가용 std 배율을
추가했다. 학습 로그에는 `entropy_error`, critic의 batch Q 평균/TD target
평균/edge mass/reward 평균을 추가했다. 이 로그 항목은 loss, gradient,
optimizer나 RNG를 변경하지 않는다. 기존 검사 105개와 subtest 7개가 통과했다.

### 이전 GPU 2 검증 이력 (penalty 변경은 철회됨)

`step_00002700.pth`, seed 0, 64 env × 400 steps를 physical GPU 2에서 검증했다.
같은 trajectory에서 기존 reward와 수정 reward를 함께 계산했을 때, 넘어짐과
겹치지 않는 목표 실패 88건에 각 -12.5, 총 -1100 reward가 추가되었다.
이 실험의 penalty 변경은 위 요청으로 철회했다. 기록은 이력으로 보존하며,
기존 reward와 동일한 조건의 성능 비교로 사용하지 않는다.

Critic은 복사본의 BN 통계만 갱신했다. 48개 환경으로 calibration하고 별도
16개 환경의 고정 batch/target으로 검사했다. 0→500회 갱신 시 TD MAE는
0.3703→0.1754, 네 가지 후보 행동의 Q 최상위 순위 변경률은 26.15%였다.
원래 모델의 weights/buffers는 그대로이며 calibration 결과는 checkpoint에
저장하거나 학습에 적용하지 않았다. 새 rollout 분포에서의 차이이며, 원래
training replay가 없어 BN 이식 오류 또는 수렴 실패의 단독 원인으로 확정하지 않는다.

결과: `logs/flashsac_goal_penalty_bn_audit_gpu2.json`.
검증 도구: `ultra/diagnose_flashsac.py --bn-audit` (CUDA_VISIBLE_DEVICES=2 필수).
회귀 검사: 101 passed, 7 subtests passed.

### Curriculum 수정 및 초기 temperature LR 비교 이력

현재 관측 curriculum은 `1 + vector_steps // 16` epoch로 진행한다.
`obs_curriculum_epoch_steps=16`은 prior horizon/epochs와 독립이다.
처음 16 steps는 epoch 1이며 epoch 500까지 초기 관측 확률을 유지한다.

당시 Temperature 전용 LR 기본값은 `5e-4 -> 5e-5` cosine decay였다.
현재 설정은 위 재검사에 적은 `1e-3 -> 1e-4`다.
Actor/critic 및 CoSIL beta의 LR은 `1e-4 -> 1e-5` 그대로다.
낮은 LR 비교군은 `--temperature-learning-rate 1e-4
--temperature-learning-rate-end 1e-5`를 지정한다. 두 실행 모두 같은 원본
student checkpoint, seed, corrected curriculum에서 새로 시작해야 한다.
이 변경 전 checkpoint는 curriculum 상태가 다르므로 exact resume를 거부한다.
이 변경은 실행 중인 Python 프로세스에 자동 적용되지 않는다.

`updates_per_step=2`, `actor_update_period=1`, snapshot 최대 500 steps,
prior schedule, replay, reward normalization 및 모델 구조는 유지했다.
로그에 `alpha_lr`, `target_entropy`, `curriculum/epoch` 및 환경이 제공하는
goal success rate/object-root goal distance/goal-progress reward를 추가했다.
높은 temperature LR의 학습 성능 향상 여부는 아직 검증되지 않았다.

`scripts/train_flashsac_finetune.sh <student.pth>`의 현재 기본값은
`--compact-critic-obs true --batch-size 16384 --num_envs 8192`다.
아래 v4 감사 결과는 full 관측 경로와 원본 FlashSAC 학습식의 비교 기준으로 남긴다.

```bash
# 기본: compact 1218, batch 16384, env 8192
bash scripts/train_flashsac_finetune.sh <student.pth>

# 기존 전체 관측 경로 선택
bash scripts/train_flashsac_finetune.sh <student.pth> --compact-critic-obs false

# 이전 batch/env까지 명시적으로 선택
bash scripts/train_flashsac_finetune.sh <student.pth> \
  --compact-critic-obs false --batch-size 2048 --num_envs 4096
```

| 항목 | compact=true (기본) | compact=false |
|---|---:|---:|
| prior의 student 입력 | 1496, 변경 없음 | 1496 |
| teacher / frozen posterior용 teacher 관측 | 4052, 변경 없음 | 4052 |
| actor 본체 입력 | 1012 + 64 = 1076 | 1076 |
| critic 상태 입력 | 1218 + 1496 = **2714** | 4052 + 1496 + 242 = **5790** |
| critic 행동 입력 | 별도 29 → 512 | 별도 29 → 512 |
| replay 저장 관측 | 1218 + 1496 + 64 = **2778** | **5612** |
| 10M 설정 / 8192 env, entropy replay | 약 **52.9 GiB** | 약 **105.6 GiB** |

CoSIL 모드는 teacher action 29 FP16을 추가해 약 0.54 GiB 더 사용한다.
learned-sphere 모델의 추가 task representation은 위 기본 Gaussian 모델 계산에
포함하지 않았다. 실제 모델의 차원과 메모리는 `--check-only`가 출력한다.

### 1218 관측의 명시적 구성

`flashsac_observations.py`가 정규화/clipping **전** `task.obs_buf`와 같은
시점의 환경 상태에서 계산한다. 기존 critic의 입력 BatchNorm이 raw scale을
정규화한다. full teacher의 채널별 평균/분산을 compact에 재사용하지 않는다.

- 공유 현재 상태 **491**: root 높이/6D 회전/선속도/각속도 13, clean 관절
  각도/속도 58, 전체 non-root 링크 위치 114, 14개 링크 회전/선속도/각속도
  168, 접촉 6, 물체 pose/속도 15, 현재 전신 IG 117.
- t+1 **348**: 전신 39개 위치 오차 117, 14개 링크 상대 회전 84,
  선속도 오차 42, 각속도 오차 42, 접촉 오차 6, 물체 오차 15, IG 오차 42.
- t+16 **377**: 위 348 + 전체 29개 관절 각도 오차.
- 추가 RL 상태 **2**: 실제 randomized root 목표 높이 오차, 목표 성공 보너스
  지급 여부. t+1 관절 각도 오차는 student local goal에 이미 있다.

모든 위치 오차는 pelvis를 포함한 **39개 전체**를 유지한다. 현재 root 상대
위치는 0이므로 현재 위치만 38개다. 회전/속도/참조 IG에는 다음 14개를 사용한다:
양쪽 hip_yaw/knee/ankle_roll, torso/mid360, 양쪽 shoulder_yaw/elbow/rubber_hand.
이 14개 선정이 최적이라는 학습 결과는 없다. body 이름으로 실제 indices를
찾고 G1 contact ordering을 검사하며, 기존 YAML의 `keyIndex`를 사용하지 않는다.
teacher의 두 current IG는 heading noise 때문에 다를 수 있으므로 reference IG를
복원한 뒤 t+1의 current IG 하나를 기준으로 두 오차를 표현한다. 추가 난수를
뽑거나 원본 teacher/student 관측을 수정하지 않는다.

runner는 현재 관측 및 **reset 전 terminal 상태**에서 compact feature를 만든다.
teacher/posterior 지도는 계속 전체 teacher 4052를 사용한다. replay는 collect 당시
compact 관측 및 latent를 보존하고 최신 환경 상태나 prior로 다시 계산하지 않는다.

v5 checkpoint에 compact 선택과 레이아웃 버전/링크 목록을 기록한다. 다른 옵션으로
resume하면 명시적으로 실패한다. v4의 full 레이아웃 호환 경로는 남아 있지만,
curriculum 수정 이전 checkpoint는 위 정책에 따라 새 실행이 필요하다.
저장된 `num_envs`와 다른 환경 수로 resume하는 것도 거부한다.

### batch 16384 / env 8192 업데이트 정렬

기준은 train_finetune의 horizon 16 / mini_epochs 4에서 minibatch를 16384로
지정한 경우다(원본 YAML의 minibatch 기본값은 여전히 8192).

| 항목 | FlashSAC 현재 기본값 |
|---|---:|
| 환경 수 | 8192 |
| prior rollout / minibatch / epochs | 16 / 16384 / 4 |
| prior 수집 행 / rollout | 131072 |
| prior optimizer updates / 16 steps | 32 |
| prior sample presentations / rollout | 524288 |
| SAC critic / actor updates / vector step | 2 / 2 |
| SAC critic / actor updates / 16 steps | 32 / 32 |
| SAC minibatch / actor period | 16384 / 1 |
| replay capacity / learning starts | 10000000 / 2000000 |

Prior는 CPU float32에 원본 student1496 + teacher4052를 복사한다.
16 steps의 저장 공간은 약 2.71 GiB이며 concat 시 일시적으로 약 5.42 GiB다.
각 epoch는 모든 행을 한 번씩 섞어서 사용한다. 마지막 미완성 rollout도
종료 전 학습하며, 마지막 작은 minibatch를 버리지 않는다.
CLI: `--prior-horizon-length`, `--prior-batch-size`, `--prior-mini-epochs`.
체크포인트 재개 시 환경/replay와 함께 미완성 prior rollout도 새로 수집한다.

SAC는 warmup 이후 매 vector step마다 replay minibatch를 두 번 샘플한다.
따라서 정상 학습 구간의 업데이트 횟수/샘플 수는 PPO 기준과 같지만,
PPO의 동일 rollout 4 epochs와는 데이터 선택 방식이 다르다. Prior 손실은
기존 frozen posterior supervision을 유지하며 PPO actor gradient를 추가하지 않는다.
Prior EMA .04는 optimizer step마다, snapshot KL 모니터는 별도 256개 관측으로
매 vector step마다 측정한다. 256은 학습 batch가 아니다.
LR, tau, 네트워크 폭, replay 용량은 이 변경으로 조정하지 않았다.

### v5 검증 결과

- 전체 회귀 검사: **71 passed, 7 subtests passed**.
- 실제 teacher 관측 생성 함수로 만든 39-body / 29-joint 입력에서 1218 구성,
  전체 위치 오차, t+16 clamp/stand-still, IG 공통 기준, 입력 불변성을 검사했다.
- compact/full replay의 actor 복원, mask 중복 처리, reset 전 terminal 상태,
  compact checkpoint 및 legacy v4 resume 조건을 검사했다.
- 실제 `00013000.pth`로 compact/full 모드 CPU prior/SAC 업데이트를 통과했다.
  8192 env 설정의 정확한 replay 추정은 compact **52.8687 GiB**,
  full **105.6256 GiB**다(기본 entropy).
- 같은 실제 checkpoint와 **16384개 합성 replay batch**로 RTX PRO 6000에서
  actor+critic 및 다음 critic-only CUDA 업데이트를 통과했다. PyTorch peak
  allocated memory는 약 **6.99 GiB**다. 이 수치는 시뮬레이터와 8192 환경의
  rollout/prior 학습 메모리를 포함하지 않는다.
- Isaac Sim 8192 환경의 통합 실행과 장시간 수렴 성능은 이번 검사에 포함하지 않았다.

## v4 full 관측 경로의 네트워크와 실제 차원

실제 `output/student/g1_student_vae/nn/g1_student_vae_00013000.pth`와
`g1_student_vae.yaml`을 로드해 CPU에서 prior 및 SAC 업데이트를 실행했다.

| 항목 | ULTRA `decoder_init=flashsac` |
|---|---|
| 원시 student 관측 | 1496 |
| actor 입력 | body 1012 + VAE latent 64 = **1076** |
| actor | BatchNorm → UnitLinear(1076, 256) → FlashSAC residual block × 2 → UnitRMSNorm → tanh Gaussian |
| 행동 | **29** |
| critic 상태 입력 | **5790** = teacher obs 4052 + student obs 1496 + mask 242 |
| critic 상태 branch | 각 Q별 BatchNorm → UnitLinear(5790, 256) → ReLU |
| critic 행동 branch | 각 Q별 UnitLinear(29, 256) → ReLU |
| critic 결합 이후 | concat 512 → BatchNorm → UnitLinear(512, 256) → residual block × 2 → UnitRMSNorm |
| critic 출력 | Q **2**개, 각 **101** categorical bins, support **[-5, 5]** |

`layer.py`, `network.py`, `distribution.py`는 TEACH 사본과 SHA-256이 일치한다.
추가한 `flashsac_critic.EncoderDoubleCritic`은 TEACH 클래스와 AST가 동일하다.
`architecture.json`과 시작 로그, checkpoint에 실제 사용한 구조를 기록한다.
actor/critic 폭과 블록 수는 각각 독립 옵션으로 설정할 수 있다.
`hidden_dim`, `num_blocks`는 공통 기본값이고, 개별 옵션의 0은 이를 상속한다.

`decoder_init=checkpoint`는 기존 ULTRA MLP/FiLM decoder를 유지하는 별도 모드다.
이를 FlashSAC actor 구조라고 표기하지 않으며, 로그에는 실제 MLP 폭을 기록한다.
실제 checkpoint 모드도 CPU 업데이트를 통과했다. MLP 폭은 [1024, 1024, 512],
actor 주 입력은 1076, local-goal skip 입력 31 + mask 1을 포함한 actor 입력
묶음은 1108이다. critic 입력은 두 decoder 모드 모두 5790이다. 로그는 actor
주 입력, actor 입력 묶음, critic 입력, 실제 replay 저장 차원을 구분한다.

## 발견한 차이와 수정

| 항목 | 수정 전 ULTRA | 수정 후 |
|---|---|---|
| critic 입력 | 상태·행동 그대로 concat | TEACH의 상태 256 / 행동 256 분리 인코더 |
| critic 관측 | actor와 같은 body + latent 1076 | 기존 PPO와 같은 privileged **5790** |
| SAC batch | 256 | **2048** |
| vector step당 critic update | 2 | **8** |
| actor update | 매 critic update | **2회당 1회**, actor를 먼저 갱신 |
| return | 1-step | **3-step**, 종료·timeout·teacher 개입 처리 |
| target EMA tau | .005 | **.01** |
| SAC LR | 고정 3e-4 | **1e-4 → 1e-5 cosine**, optimizer별 update 수 기준 |
| reward / value support | 고정 reward × .1 / [-100, 100] | upstream return normalization, G_max=5 / **[-5, 5]** |
| temperature | log-alpha loss, target -action_dim | **alpha × (entropy − target)**, sigma=.09로 target 계산 |
| CoSIL beta | log-beta loss | **beta × (target_divergence − divergence)** |
| actor BatchNorm | 현재 관측만 | **현재·다음 관측 합쳐 계산** |
| target critic BatchNorm | inference, online buffers 복사 | **현재·다음 관측에서 training=True**, target 자체 통계 유지 |
| SAC gradient | norm 1로 clip | 원본처럼 **Adam 후 weight normalization**, prior clipping은 유지 |
| rollout noise | 매번 독립 noise | **truncated zeta(2, 16)**로 noise 유지 기간 샘플링 |
| DAgger threshold | 매 step 덧셈 | **32 step마다 곱셈(exp)**, [1e-3, 1e3] 제한 |
| DAgger mixed env | 앞쪽 절반 | 전체 env index에 균등 배치 |
| cycle_mode=false replay | raw 관측에서 prior 재계산 | 수집한 latent 저장, n-step 적용 |
| 마지막 SAC 추가 학습 | 없음 | perception/snapshot 고정 후 handover 완료, **6400 vector steps** 추가 |

정규화 통계, LR scheduler, 지연 actor update 위치, 마지막 SAC 진행량을
checkpoint에 저장한다. 학습식과 critic 구조가 바뀌었으므로 v1/v2/v3 checkpoint를
동일 학습의 재개로 간주하지 않는다. v4부터 정확한 설정/구조 검사를 거쳐 재개한다.
이전 학습은 원래 pretrained student를 `--resume_from`으로 넣어 새로 시작해야 한다.
replay와 env 상태는 저장하지 않으므로 재개 후 replay는 다시 채운다.

## replay 용량과 학습 시작 조건

요청에서 제시한 `replay_capacity=10_000_000`, `learning_starts=2_000_000`은
유지했다. **현재 TEACH의 `buffer_min_length` 기본값은 2,600,000**이다.
그 숫자까지 맞추려면 `--learning-starts 2600000`을 사용한다.

ULTRA는 완성된 n-step window 중 실제 sampling 가능한 valid 시작 행을 센다.
학습 시작과 새 generation 인계에 같은 기준을 적용한다. TEACH의 현재
`InterventionNStepReplay.__len__`은 valid mask를 제외하기 전의 완성된 행 슬롯을
세므로 두 threshold가 가리키는 집계 방식도 완전히 같지는 않다.

할당 용량은 `floor(replay_capacity / num_envs) * num_envs`이다.
4096 env이면 10,000,000 요청의 실제 용량은 **9,998,336** 슬롯이다.
마지막 n-step 구간은 bootstrap 때문에 아직 sample할 수 없다.
snapshot 교체 시 이전 세대의 마지막 경계 window도 제외한다.
인계 중에는 이전 generation만, 인계 후에는 새 generation만 sampling한다.
reset 직후의 공유 terminal-state 슬롯은 sample 시작점에서 제외된다.

cycle 최소 용량 검사는 다음과 같다. reset으로 invalid 행이 생기므로 실제로는
이 최소치보다 여유를 둬야 한다. 이전 세대에 valid 데이터가 부족해지면 update는
대기하며 다른 세대 데이터를 섞어 쓰지 않는다.

```text
2 * ceil(learning_starts / num_envs) * num_envs + 2 * n_step * num_envs
```

기존 `output/finetune_flashsac_vae13000/20261201_002315_346850/arguments.json`에는
**replay_capacity=131072, learning_starts=16384, batch_size=16384, num_envs=8192**가
기록돼 있다. 그 실행에 현재 파일의 1000만/200만 기본값이 적용됐다고 볼 수 없다.
기존 실행 결과와 로그는 변경하지 않았다.

### privileged replay 중복 제거

`flashsac_replay.PrivilegedReplayLayout`은 critic이 기존
`UltraBuilder._build_critic_input`과 동일한 입력을 받도록 다음과 같이 구성한다.

```text
저장: teacher_obs 4052 | student_obs 1496 | 수집 당시 latent 64 = 5612

actor batch:  student_obs의 body 1012 + 저장한 latent 64 = 1076
critic batch: teacher_obs 4052 + student_obs 1496 + student_obs의 mask 242 = 5790
```

- mask 242는 student_obs 안에 있으므로 별도 저장하지 않는다.
- actor body 1012, checkpoint decoder의 local-goal/keep mask도 student_obs에서
  꺼내므로 복제하지 않는다. learned sphere 모드의 task representation만
  latent 옆에 추가로 저장한다.
- 현재 상태와 다음 상태를 별도 배열에 중복 저장하지 않는다. 시간 순 FIFO에서
  다음 슬롯이 next state이며, reset terminal state와 generation 경계도 보존한다.
- entropy 모드는 teacher action 저장을 생략한다. CoSIL 모드만 현재/다음 상태의
  teacher action을 같은 시간 순 슬롯에 저장한다.
- teacher/student 관측은 정규화, noise, masking이 다르므로 같은 물리량처럼
  보이더라도 서로 대체하지 않는다. 기존 critic이 보던 정보를 유지한다.
- 오래된 latent를 새로운 prior로 재계산하지 않는다. replay 세대에 맞는 수집
  당시 feature를 그대로 보관한다.

기본 float16 관측, float32 실행 행동/reward, 종료·개입·valid flags 기준:

| 설정 | 10,000,000 요청 / 4096 env의 실제 메모리 |
|---|---|
| entropy | 약 **105.7 GiB** |
| cosil / cosil_entropy | 약 **106.2 GiB** |

기존처럼 critic 5790과 actor 1076을 따로 저장하면 상태당 6866개 값이 필요하다.
5612개로 공유하므로 상태당 1254개 float16 값, 1000만 슬롯 기준 약 23.4 GiB를
줄인다. next state까지 별도 복사하는 비용도 없다. `--check-only`는 replay를
실제로 할당하지 않고 정확한 바이트 추정치를 출력한다. 실제 생성 시에는
`MemAvailable`을 확인하고 공간이 부족하면 명시적으로 실패하며 용량을 줄이지 않는다.

## 의도적으로 남긴 ULTRA 차이와 검증 한계

- **critic 관측의 내용과 차원은 환경에 따라 다르다.** actor/critic 입력을 분리하고
  privileged critic을 쓰는 구성은 복원했다. TEACH README의 skateboard 예는
  actor 525 / critic 1187 / 행동 23차원이다. ULTRA는 actor 1076 / critic 5790 /
  행동 29차원이며, 기존 ULTRA PPO의 privileged 상태를 그대로 사용한다.
- **perception은 다르다.** TEACH의 depth CNN/GRU와 latent/object MSE 대신
  ULTRA의 pretrained VAE posterior가 prior를 지도한다. Gaussian 모드는 KL,
  learned sphere 모드는 projected latent/task representation MSE를 사용한다.
  supervision batch와 업데이트 빈도도 다르다. EMA tau=.04는 ULTRA의 각 prior
  update에 적용되므로 TEACH의 32-step rollout 단위 EMA와 시간척도가 다르다.
- **초기 actor transfer는 다르다.** `flashsac` 모드는 FlashSAC actor를 새로
  초기화한다. TEACH는 FlashSAC teacher checkpoint에서 호환 가중치를 옮긴다.
  ULTRA pretrained decoder를 유지하는 옵션은 `checkpoint` 모드다.
- snapshot plateau는 ULTRA의 EMA prior KL을 사용한다. TEACH의 latent RMSE가
  아니다. window/age는 TEACH iteration 32 vector steps로 환산했다.
  TEACH의 선택 기능인 error trigger, 초기 teacher latent, zero-depth snapshot,
  별도 teacher perception warmup은 이 VAE 경로에 구현하지 않았다.
- TEACH 기본 DAgger 개입률 .6과 달리 ULTRA 기본값 0은 유지했다.
  TEACH multiseed launcher 역시 entropy + 개입률 0을 기본으로 전달한다.
- trainer의 SAC 업데이트는 FP32 eager 실행이다. TEACH의 AMP/compiled trainer
  성능과 같다고 검증하지 않았다. 네트워크/학습식 수치 비교는 FP32 기준이다.
- 실제 Isaac Sim 장시간 학습, 수렴 성능, GPU throughput은 이번 검사에 포함하지
  않았다. 임의의 새 학습 run을 실행하거나 기존 run을 재시작하지 않았다.

## v4 검증 이력

privileged replay(v4) 변경 후 최종 전체 회귀 검사: **59 passed, 7 subtests passed**.
실제 `00013000.pth`로 기본 FlashSAC decoder/entropy, checkpoint decoder/CoSIL-entropy
두 경로의 CPU prior/SAC 업데이트를 실행했다. 두 경로 모두 critic 입력 5790,
replay 저장 5612차원이며, 메모리 추정은 각각 105.6689 / 106.2090 GiB다.
이후 CPU RAM 검증에서는 기존 5612차원 replay의 실제 9,998,336 슬롯을 모두
기록하고 FIFO wrap 및 3-step sample을 검증했다. replay 105.67 GiB,
프로세스 RSS 106.32 GiB, process swap 0으로 통과한 뒤 메모리를 해제했다.
장시간 시뮬레이터 학습은 실행하지 않았다.

`tests/test_flashsac_finetune.py`에는 아래 검사를 포함한다.

- vendored SHA-256 및 TEACH critic 클래스 AST 동일성.
- TEACH `_update_networks`와 동일 초기 가중치·배치·난수로 4 update 비교.
- TEACH `_cosil_update_networks` 함수 본문을 직접 실행해 두 CoSIL 모드 각각
  4 update 비교. actor/critic/target의 모든 state tensor 및 alpha/beta 검사.
- TEACH replay `gather`와 랜덤 reset/개입/wraparound에서 수치 비교.
- terminal/timeout/개입의 정확한 n-step return과 bootstrap discount.
- valid row threshold, generation 격리, FIFO wraparound, prior gradient 분리.
- fake env로 실제 runner를 실행해 handover 후 SAC tail만 세는지 검사.
- LR/normalizer/optimizer/update phase/snapshot/tail checkpoint 복원.
- 기존 PPO critic 입력과 packed replay 복원값의 일치, 두 decoder 및 sphere prior.
- teacher 관측을 바꿔도 actor 입력은 그대로인지, cached latent가 유지되는지 검사.
- entropy에서 teacher action 배열 생략, 실제 tensor 할당량과 메모리 추정치 일치.
- 실제 runner의 reset 전 terminal privileged 관측 보존, 공유 입력의 generation 격리.

```bash
PYTHONPATH=ultra TORCH_COMPILE_DISABLE=1 python -m pytest -q tests

bash scripts/train_flashsac_finetune.sh \
  output/student/g1_student_vae/nn/g1_student_vae_00013000.pth \
  --check-only --seed 0
```

차등 테스트는 로컬 TEACH checkout을 읽으며, 그 checkout이 없는 환경에서는
해당 테스트만 skip한다. 나머지 회귀 검사는 ULTRA 단독으로 실행한다.
