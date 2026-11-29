# Proposal: MPC Locomotion and the Self-Charging Policy

Status: **proposal** (2026-11-29). Items marked **TODO** need a measurement or a
team decision before implementation.

**Goal:** from any starting position in the known environment, the robot
walks to the dock and successfully connects its contact to the dock's contact
point (connector coupled, charging detected), without falling or colliding.
**Target: 80 % success rate in the real environment, over trials starting
from randomly sampled positions.**

**Input:** any start position in the known environment (map and dock location
known) + onboard sensing. **Output:** the joint trajectory `a_0..a_T` the
real robot executes until the contact couples; each `a_t` is the 18 servo
position targets at control step t (50 Hz). Navigation/docking commands
(moves or `(vx, vy, wz)`) are internal and turned into `a_t` by locomotion.

Context (see `docs/midterm_report/`):

| Track | State at midterm |
|---|---|
| Stock rigid gait | walks on flat ground; falls on 0.5 cm bumps (50 %) and 10 N pushes (30 %) |
| PPO walking | balances, survives 6 N pushes, but does not walk (0.03 vs 0.21 m/s) |
| Navigation (GuidedPPO) | 10 M steps in sim, chooses stock clips; not run on the robot |
| Docking | not started |

---

## 1. MPC Locomotion Controller

### 1.1 Why this formulation

The TonyPi servos are **position-controlled bus servos** (0–1000 pulse over
240°, no torque mode, no foot force sensors). Whole-body torque MPC is
therefore not an option. We use the standard small-humanoid approach:

> **Linear Inverted Pendulum (LIPM) CoM MPC → footstep + swing trajectories →
> leg inverse kinematics → servo position targets**

This is the same structure as ZMP preview control (Kajita et al., 2003) and
linear walking MPC (Wieber, 2006). Both run comfortably on an embedded CPU.

### 1.2 Pipeline

```
 (vx, vy, wz) command  (from navigation / docking)
        │
        ▼
 Footstep planner ──► next N footholds (step length/width/yaw limits)
        │
        ▼
 LIPM MPC (QP) ──────► CoM trajectory + ZMP inside support polygon
        │
        ▼
 Swing-foot trajectory (cubic / Bezier, clearance h_sw)
        │
        ▼
 Leg IK (analytic, 5 DOF/leg) ──► 10 leg joint angles + fixed arm/head pose
        │
        ▼
 Pulse conversion (servo_map ZERO/SIGN, roll sign −1) ──► bus servos @ 50 Hz
        ▲
        │ IMU (gyro + accel) + servo position readback
 State estimator + stabilizer (ankle/hip strategy, DCM feedback)
```

### 1.3 MPC problem

LIPM per horizontal axis, CoM height `z_c` constant:

```
x_{k+1} = A x_k + B u_k,   x = [c, ċ, c̈],  u = jerk
p_k     = c_k − (z_c / g) c̈_k            (ZMP)
```

| Item | Proposal |
|---|---|
| CoM height `z_c` | from the model's standing pose (pelvis 0.275 m) — **TODO** compute CoM in MuJoCo |
| Sample time / horizon | Δt = 0.1 s, N = 16 (1.6 s ≈ 2 steps); re-solve every 20 ms |
| Cost | ‖ZMP − foot centre‖² + w_v‖ċ − v_cmd‖² + w_j‖jerk‖² |
| Constraints | ZMP inside the stance foot (shrunk by a safety margin); step length ≤ L_max, width in [W_min, W_max], yaw step ≤ 20° |
| Footstep adaptation | footholds as extra decision variables (Herdt et al. style) so pushes are absorbed by stepping |
| Solver | OSQP or qpOASES (condensed QP, ~50 variables); fall back to precomputed preview gains if the Pi is too slow |
| Gait timing | step period T_s ≈ 0.4–0.5 s, double support 20 % — **TODO** tune against the stock clip (0.75 s per `go_forward` cycle) |

Starting values for step limits come from the stock clips (forward ≈ 8 cm per
clip, side-step ≈ 5 cm, turn ≈ 20°), then are pushed further in simulation.

### 1.4 Feedback without force sensors

- **State estimate:** CoM from forward kinematics of servo readback, rotated by
  the IMU orientation (complementary filter on gyro + accel).
- **ZMP estimate:** from CoM acceleration (IMU), since there are no foot
  force sensors.
- **Stabilizer:** divergent component of motion (DCM) feedback shifts the ZMP
  reference; ankle roll/pitch absorb small errors and hip roll absorbs larger
  ones.
- **Servo lag:** model the position loop as a first-order lag + 1-step delay
  (already simulated in our walking environment). **TODO** identify it from a step
  response on the real servos.

### 1.5 Implementation plan

| Step | Deliverable | Where |
|---|---|---|
| 1 | Leg IK + pulse conversion, verified by reproducing the stock `go_forward` clip in sim | `control/ik.py` |
| 2 | Offline ZMP preview walking (no feedback) in MuJoCo on flat ground | `control/mpc/` |
| 3 | Closed-loop MPC + DCM stabilizer; same command schedule as `report_policy_eval.py` | `sim/scripts/` |
| 4 | Robustness sweep with the **same harness** as `rigid_gait_test.py` (pushes 0–20 N, bumps 0–3 cm) | report figure |
| 5 | Timing on the robot's onboard computer; then real-robot flat walking | `control/` |

### 1.6 Comparison with RL (fills the report's RL vs MPC table)

| Metric | Test |
|---|---|
| Forward-speed / yaw MAE | 20 s scripted command schedule, 10 seeds |
| Push robustness | lateral 0.1 s pushes 0–20 N, survival rate |
| Terrain robustness | random tiles 0–3 cm |
| Compute | median / p99 solve time on the robot |
| Sim-to-real effort | parameters to identify; first-day result on the robot |

**Decision rule:** pick the controller with the higher push + terrain survival
that tracks commands within 0.05 m/s. If both are usable, keep MPC as the
baseline and train RL as a **residual** on top of it (MPC reference + learned
correction), which usually transfers better than either alone.

---

## 2. Self-Charging Policy

### 2.1 Requirements

- Contact: a **magnetic male–female pair** carrying the charging current, one
  half on the dock, one on the robot. Magnets pull the halves together once
  close (**TODO** measure the capture range).
- The robot's contact is **on its back, opposite the camera** (so the charging
  electronics do not get in the way of the robot's other movements). The
  robot cannot see the dock while connecting, so it must turn around and back in.
- Known environment: room map and dock pose are known in advance.

### 2.2 Hardware proposal

| Part | Proposal |
|---|---|
| Robot-side contact | on the back, opposite the camera — **TODO** mount height |
| Dock | wall plate with the dock-side contact on a spring-loaded holder, plus a **V-shaped funnel** that guides the robot's back into the capture range |
| Charge detection | sense voltage on the charge line / battery rise — **TODO** check the controller board's battery reading in the Hiwonder SDK |

The funnel is the key: walking error is centimetre-level (stock steps are
5–8 cm) while the contact needs millimetre alignment, so mechanics must absorb what
control cannot.

### 2.3 Behaviour (hierarchical state machine)

```
 MONITOR ──battery < V_low──► NAVIGATE ──at pre-dock pose──► ALIGN
                                                              │
     ┌──────────── retry (≤ 3) ◄──── no charge ◄──── BACK-IN ◄─ TURN
     ▼                                                         
  FAIL → stand & alert             charge detected ──► CHARGING ──full──► UNDOCK
```

| State | Controller | Exit condition |
|---|---|---|
| MONITOR | battery voltage polling | V < V_low (**TODO** threshold) |
| NAVIGATE | GuidedPPO nav policy; goal = pre-dock pose 0.5 m in front of the dock (from the known map) | within 0.10 m and 10° of the pre-dock pose |
| ALIGN | P-controller on the lateral offset and heading to the known dock pose (robot position from odometry) → small velocity commands (MPC) or side-step/turn clips | lateral error < 1 cm, heading < 3° |
| TURN | in-place 180° turn (MPC yaw command or turn clips), IMU yaw closes the loop | yaw error < 3° |
| BACK-IN | slow backward steps, dead reckoning from the aligned pose; funnel corrects residual error | charge detected, or a bump on the IMU without charge |
| CHARGING | stand still, low-power pose | battery full |
| UNDOCK | 2–3 forward steps (magnetic quick release) | clear of the dock |

On failure, the robot walks forward to the pre-dock pose and repeats ALIGN
(max 3 tries, then stands and reports).

### 2.4 Learned alternative for ALIGN + TURN + BACK-IN

If the scripted controller misses the target success rate, we train a **docking
policy** using the same recipe as navigation:

- **Sim:** dock + funnel + magnet capture modelled in MuJoCo; randomized start
  pose around the pre-dock pose, odometry noise, step noise.
- **Observation:** estimated dock pose relative to the robot (map + odometry),
  IMU yaw, previous action.
- **Action:** small discrete moves (±1–2 cm steps, ±5° turns), or a velocity
  command to the MPC.
- **Teacher:** the scripted state machine with privileged true pose, faded to
  zero (BC → mixed rollouts → DAgger, as in GuidedPPO).
- **Reward:** +100 on contact, −distance/heading error to the contact pose,
  −1 per funnel collision with the side walls.

### 2.5 Error budget (to be filled from measurements)

| Source | Expected | After |
|---|---|---|
| Navigation arrival | 0.20 m (nav arrive radius) | ALIGN |
| Odometry error at the pre-dock pose | **TODO** | ALIGN |
| 180° turn drift | **TODO** (stock turn ≈ 20° steps) | IMU loop |
| Back-in drift over ~0.3 m | **TODO** | funnel |
| Funnel mouth / capture range | **TODO** / **TODO** | magnets |

Requirement: every row after ALIGN must stay inside the funnel mouth, and the
funnel exit must be inside the magnet capture range.

### 2.6 Milestones

| # | Milestone | Pass criterion |
|---|---|---|
| D1 | Contact mount + dock with funnel built | robot pushed by hand docks from ±3 cm, ±10° |
| D2 | Charge detection on the robot | charge state read within 1 s of contact |
| D3 | ALIGN on the robot (odometry + known dock pose) | 10/10 within 1 cm, 3° |
| D4 | TURN + BACK-IN from the aligned pose | ≥ 80 % contacts |
| D5 | Full loop from any start position: battery-low trigger → navigate → dock → charge | connector coupled and charging detected, no fall; ≥ 80 % over trials from randomly sampled start positions in the room |

---

## 3. Open decisions (team)

1. Robot-side contact mount height (location: on the back).
2. Dock funnel dimensions (depend on the measured capture range).
3. Battery-voltage source and low-battery threshold.
4. Whether ALIGN/BACK-IN use MPC fine steps (needs §1 working) or stock clips.

## References

- S. Kajita et al., "Biped walking pattern generation by using preview control
  of zero-moment point," ICRA 2003.
- P.-B. Wieber, "Trajectory free linear model predictive control for stable
  walking in the presence of strong perturbations," Humanoids 2006.
- A. Herdt et al., "Online walking motion generation with automatic footstep
  placement," Advanced Robotics, 2010.
- J. Englsberger et al., "Three-dimensional bipedal walking control based on
  divergent component of motion," IEEE T-RO, 2015.
