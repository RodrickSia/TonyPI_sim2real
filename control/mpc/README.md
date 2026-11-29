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

Same protocol as `sim/scripts/rigid_gait_test.py` (10 runs per level, 10 s, walking
at 0.1 m/s from t = 1 s).

| | Stock rigid gait | MPC, open loop | MPC + IMU stabiliser |
|---|---|---|---|
| Speed (0.05 / 0.1 / 0.15 m/s command) | fixed 0.048 m/s | 0.029 / 0.076 / 0.119 | 0.046 / 0.086 / 0.134 |
| Push survival 8 / 10 / 12 / 15 N | 70 / 70 / 50 / 50 % | 100 / 100 / 90 / 0 % | 90 / 80 / 60 / 0 % |
| Bump survival 0.5 / 1 / 1.5 / 2 cm | 50 / 0 / 10 / 0 % | 100 / 50 / 20 / 0 % | 80 / 50 / 40 / 10 % |

- The MPC walks at a commanded speed (the rigid gait has one fixed speed) and is much
  more robust on uneven ground.
- Feet slip, so the real speed is 10–40 % below the command.
- Neither version survives 15 N pushes: ankle/hip corrections cannot absorb that
  much momentum, the robot needs to step. Capture-point foot placement
  (`k_step > 0`) helped slightly against 15 N pushes but made the robot trip on
  bumps, so it is off.
- The stabiliser improves speed tracking and large bumps but costs some push
  robustness; its gains are not tuned yet.

## Not done yet

- ZMP constraints as inequalities (needs a QP solver such as OSQP); the current MPC
  only tracks the ZMP reference.
- Real-robot run: pulse conversion (servo map), IMU orientation filter, timing on
  the onboard computer.
- Gain tuning and servo-lag identification.
