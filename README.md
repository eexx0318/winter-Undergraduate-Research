# 🦆 마이크로덕 걷기 오리 모음

팀이 설계한 로봇 오리 **마이크로덕**을 시뮬레이션에서 강화학습으로 걷게 한 결과다. 최종 목표는 조이스틱으로 조종하는 것이다.

## 한눈에 보기

| 파일 | 학습 횟수 | 이어받은 오리 | 바꾼 것 | 한 줄 특징 |
|---|---|---|---|---|
| `duck_old_5499.onnx` | 5,500회 | 없음 | 학습 설정은 원본 그대로 | 안정적으로 걷지만 시킨 것보다 느림 |
| `duck_new_8499.onnx` | 8,500회 | `old_5499` | 속도 채점을 엄격하게 | 앞으로 가장 빠르고 느린 명령에도 가장 잘 반응 |
| `duck_slow_11498.onnx` | 11,500회 | `new_8499` | 느린 직진 연습 추가 | 뒤로 가장 빠르지만 앞으로는 조금 느려짐 |

```
old_5499  ──속도 채점 엄격하게──▶  new_8499  ──느린 직진 연습 추가──▶  slow_11498
 5,500회          +3,000회           8,500회          +3,000회           11,500회
```

## 바꾼 파라미터

표에 없는 설정은 세 오리가 모두 같다.

| 파라미터 | 파일 | `old_5499` | `new_8499` | `slow_11498` |
|---|---|---|---|---|
| `track_linear_velocity`의 `std` | `microduck_velocity_env_cfg.py` | `sqrt(0.1)` | **`sqrt(0.05)`** | `sqrt(0.05)` |
| 직진 연습 오리의 앞뒤 속도 명령 | `mdp.py` | 앞으로 0.3~0.4 m/s | 앞으로 0.3~0.4 m/s | **앞뒤 0.05~0.4 m/s (30%는 뒤로)** |
| 추가 학습 횟수 | 실행 옵션 | 5,500 | +3,000 | +3,000 |

### 5,500회 → 8,500회: 속도 채점을 엄격하게

```py
# 변경 전
cfg.rewards["track_linear_velocity"].params["std"] = math.sqrt(0.1)

# 변경 후
cfg.rewards["track_linear_velocity"].params["std"] = math.sqrt(0.05)
```

| 상황 | 변경 전 점수 | 변경 후 점수 |
|---|---|---|
| 0.1을 시켰는데 서 있음 | 90% | 82% |
| 0.3을 시켰는데 0.19로 걸음 | 89% | 79% |
| 0.3을 시켰는데 서 있음 | 41% | 17% |

### 8,500회 → 11,500회: 느린 직진 연습 추가

원래는 직진만 연습하는 오리(전체의 약 20%)에게 항상 0.3 m/s 이상을 시킨다. 이 오리들의 명령을 0.05~0.4 m/s에서 다시 뽑도록 `VelocityCommandCommandOnly._resample_command`에 아래 코드를 추가했다.

```py
fwd = env_ids[self.is_forward_env[env_ids]]
if len(fwd) > 0:
    v = torch.empty(len(fwd), device=self.device).uniform_(0.05, 0.4)
    v[torch.rand_like(v) < 0.3] *= -1.0
    self.vel_command_b[fwd, 0] = v
```

## 측정 결과

`duck_speed.py`로 조종 시뮬레이션에서 명령마다 10초씩 쟀다. 바닥 마찰은 1.0이고 밀지 않았다. 세 오리 모두 한 번도 넘어지지 않았다. **굵은 글씨**는 시킨 값에 가장 가까운 값이다.

| 명령 | `old_5499` | `new_8499` | `slow_11498` |
|---|---|---|---|
| 앞 0.1 m/s | 0.00 | 0.00 | 0.00 |
| 앞 0.2 m/s | 0.12 | **0.15** | **0.15** |
| 앞 0.3 m/s | 0.17 | **0.22** | 0.19 |
| 앞 0.4 m/s | 0.21 | **0.27** | 0.23 |
| 뒤 0.1 m/s | 0.00 | 0.00 | 0.00 |
| 뒤 0.3 m/s | 0.18 | 0.22 | **0.26** |
| 왼쪽 옆 0.2 m/s | 0.06 | 0.06 | **0.08** |
| 오른쪽 옆 0.2 m/s | 0.06 | **0.07** | **0.07** |
| 왼쪽 회전 1.0 rad/s | 0.79 | **0.93** | 0.91 |
| 오른쪽 회전 1.0 rad/s | **0.98** | 0.95 | 1.04 |

**걷기 시작하는 명령 속도** (이보다 느리게 시키면 서 있음)

| 방향 | `old_5499` | `new_8499` | `slow_11498` |
|---|---|---|---|
| 앞으로 | 0.15 m/s | **0.14 m/s** | 0.16 m/s |
| 뒤로 | 0.20 m/s | **0.16 m/s** | 0.20 m/s |

## 오리별 특징

| | 잘하는 것 | 아쉬운 것 |
|---|---|---|
| **`old_5499`** | 넘어지지 않고 모든 방향으로 움직임 | 앞뒤 속도가 시킨 값의 53~60%. 왼쪽 회전이 오른쪽보다 약함 |
| **`new_8499`** | 앞 속도가 `old`보다 25~29% 빠름. 좌우 회전이 고름 | 0.1 m/s에서 안 걸음. 옆걸음이 약함 |
| **`slow_11498`** | 뒤 0.3 m/s에서 0.26으로 가장 빠름 | 노렸던 0.1 m/s에서 여전히 안 걸음. 앞 0.3, 0.4 m/s가 `new`보다 느림 |

## 공통 학습 조건

| 항목 | 값 |
|---|---|
| 학습 코드 | [pollen-robotics/microduck_rl](https://github.com/pollen-robotics/microduck_rl) 커밋 `5cb94ac` (mjlab 1.3.0, MuJoCo Warp, PPO) |
| 과제 | `Mjlab-Velocity-Flat-MicroDuck` (평평한 바닥) |
| 오리 몸 | 팀 설계로 교체 (`robot_walk.xml`, `assets/team/*.stl`) |
| 동시에 학습한 오리 수 | 3,072마리 |
| 컴퓨터 | RTX 3060 Laptop 6 GB, WSL2 Ubuntu |
| 속도 명령 범위 | 앞뒤 ±0.4 m/s, 옆 ±0.3 m/s, 회전 ±1.0 rad/s |
| 발바닥 마찰 범위 | 0.7~1.3 |
| 밀기 | 3~6초마다 ±0.3 m/s |
| 정책 입력 / 출력 | 65개 / 15개, 1초에 50번 |

**점수 배점** (세 오리 모두 같음)

| 상점 | 배점 | 벌점 | 배점 |
|---|---|---|---|
| `track_linear_velocity` 앞뒤·옆 속도 | 2.0 | `action_rate_l2` 떨림 | -0.1 → -1.0 |
| `track_angular_velocity` 회전 속도 | 2.0 | `head_pose_bias` 고개 처짐 | 0 → 3.0 (식 자체가 음수) |
| `upright` 몸통 똑바로 | 2.0 | `foot_clearance` 발 끌기 | -2.0 |
| `air_time` 발 들기 | 3.0 | `foot_swing_height` 발 높이 | -0.25 |
| `head_pose_tracking` 고개 명령 | 2.0 | `foot_slip` 미끄러짐 | -0.1 |
| `pose` 기본 자세 | 1.0 | `self_collisions` 몸끼리 부딪힘 | -1.0 |
| `mouth_tracking` 입 명령 | 1.0 | `dof_pos_limits` 관절 한계 | -1.0 |
| | | `body_ang_vel` 몸통 흔들림 | -0.05 |
| | | `angular_momentum` 몸 전체 회전 | -0.02 |

`→`는 학습 초반(1,500회까지)에 점점 커지는 값이다.

## 써 보기

`microduck_rl_minuchok` 폴더에서 실행한다.

```
uv sync
uv run scripts/infer_policy.py --walking ducks/duck_new_8499.onnx --new-cmd-obs --scene src/mjlab_microduck/robot/microduck/scene_walk.xml
```

속도 비교하기

```
uv run python duck_speed.py ducks/duck_old_5499.onnx ducks/duck_new_8499.onnx ducks/duck_slow_11498.onnx
```

| 키 | `↑` `↓` | `←` `→` | `A` `E` | `스페이스` | `Q` |
|---|---|---|---|---|---|
| 동작 | 앞뒤 | 옆걸음 | 왼쪽, 오른쪽 회전 | 멈춤 | 끄기 |

`scripts/infer_policy.py`의 조종 최대 속도(`policy.vel_max_x`)가 0.1로 되어 있으면 앞뒤 키를 눌러도 걷지 않는다. 0.3으로 바꾸고 `policy.vel_min_x`는 -0.3으로 바꾼다.

## 다음 실험

`new_8499`에서 이어서, 움직이라는 명령을 받고도 두 발이 0.5초 넘게 땅에 붙어 있으면 감점하는 `lazy_standing`(배점 -2.0)을 추가해 3,000회 더 학습한다. 이 폴더의 코드에는 이 감점이 이미 들어 있지만, **위의 세 오리는 이 감점 없이 학습했다.**

## 출처와 라이선스

학습 코드는 Pollen Robotics의 microduck_rl(Apache-2.0)을 고친 것이고, 원본 3D 모델은 CC BY-NC-SA 4.0이다. 자세한 내용은 [LICENSE](../LICENSE)와 [LICENSE-MODELS.md](../LICENSE-MODELS.md)에 있다.
