# LIPM-MPC walking controller

Velocity command `(vx, vy)` in, 18 servo position targets out, at 50 Hz. Same
interface as the RL walking policy, so either can drive the robot.

```
cmd (vx, vy) ─► gait.py      footsteps + ZMP reference over the next 1.6 s
             ─► lipm.py      LIPM MPC (x and y): CoM trajectory that keeps the ZMP on the stance foot
             ─► leg_ik.py    pelvis + foot targets ─► 5 joint angles per leg (feet kept flat)
IMU ─────────► walker.py     tilt/gyro PD stabiliser on ankles and hip roll ─► 18 joint targets
```

| File | What it does |
|---|---|
| `lipm.py` | Linear inverted pendulum, CoM jerk as input; condensed unconstrained QP over N = 80 steps of 20 ms, solved in closed form (one matrix-vector product per tick) |
| `gait.py` | Step timing (0.32 s single + 0.08 s double support), footsteps from the command, swing-foot path, ZMP reference |
| `leg_ik.py` | Damped least-squares IK on the MuJoCo model, 5×5 per leg (foot position + flat sole) |
| `walker.py` | Ties it together; IMU stabiliser; optional capture-point foot placement (off) |

The controller only uses signals the real robot has (command, IMU orientation and
gyro). No simulator state is fed back. Turning (`omega_z`) is not supported: the legs
have no hip-yaw joint.

## Run

```bash
MUJOCO_GL=egl uv run python -I sim/scripts/mpc_walk_test.py              # with IMU stabiliser
MUJOCO_GL=egl uv run python -I sim/scripts/mpc_walk_test.py --no-stabilizer
```

Writes `mpc_walk.mp4`, `mpc_strip.png`, `mpc_robustness.png` and `mpc_metrics.json`
(default: `docs/midterm_report/figures/`).

## Results in simulation (2026-11-29)

Same protocol as `sim/scripts/rigid_gait_test.py`: 10 runs per level, 10 s, walking
at 0.1 m/s from t = 1 s. Default settings: feet 8 cm apart, `k_tilt` 0.5,
`k_rate` 0.15, chosen by a parameter sweep.

| | Built-in walk | MPC, tuned defaults |
|---|---|---|
| Speed at 0.05 / 0.1 / 0.15 m/s command | fixed 0.048 m/s | 0.045 / 0.083 / 0.139 m/s |
| Push survival 8 / 10 / 12 / 15 / 20 N | 70 / 70 / 50 / 50 / 0 % | 100 / 100 / 80 / 70 / 0 % |
| Bump survival 0.5 / 1 / 1.5 / 2 / 3 cm | 50 / 0 / 10 / 0 / 0 % | 100 / 100 / 90 / 40 / 20 % |

- The first version, with feet 6.6 cm apart and `k_tilt` 1.0, survived 15 N pushes
  in 0% of runs and 1 cm bumps in 50%; the wider stance and softer, better damped
  IMU feedback fixed most of that.
- Feet slip, so the real speed is 7-17 % below the command.
- Both fall at 20 N. Capture-point foot placement (`k_step > 0`) helped against
  pushes in early tests but made the robot trip on bumps, so it is off.

## Not done yet

- ZMP constraints as inequalities (needs a QP solver such as OSQP); the current MPC
  only tracks the ZMP reference.
- Real-robot run: pulse conversion (servo map), IMU orientation filter, timing on
  the onboard computer.
- Gain tuning and servo-lag identification.
