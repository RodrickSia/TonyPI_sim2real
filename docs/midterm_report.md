# Midterm Report (Draft)

> Working draft of the midterm report, to be converted
> to LaTeX later (target length 10–15 pages). Items marked **TODO** are
> placeholders the team still has to fill in.

## 1. Project Description and Objectives

### 1.1 Problem statement

We are building a **self-charging module** for the Hiwonder TonyPi humanoid
robot that lets it recharge itself in a **known environment**. A full
self-charging cycle has three stages:

1. **Locomotion**: the robot must walk reliably enough to reach the charging
   point.
2. **Navigation**: the robot must plan a path to the charging point and avoid
   obstacles on the way.
3. **Docking**: once it arrives, the robot must turn around and press its
   charging contact onto the charging dock.

The dock is **very small** (see Figure 1). The robot therefore has to
compensate for errors in both its global position in the known environment and
the exact position of the charging contact relative to the dock, which makes
docking the hardest precision task in the pipeline.

> **TODO (Figure 1):** insert a photo of the charging dock, with dimensions.

### 1.2 Application context

<!-- TODO: describe the target scenario (e.g. long-running autonomous operation in a lab or home without human intervention for recharging). -->

### 1.3 System inputs and outputs

| | Description |
|---|---|
| **Inputs** | 18 servo positions (bus-servo pulse readings), onboard IMU (accelerometer and gyroscope), camera images (for detection and localization), a map of the known environment, the charging-dock location |
| **Outputs** | Joint position targets for the 18 servos (16 body + 2 head), produced by a locomotion controller that follows velocity commands `(vx, vy, yaw_rate)` from the navigation layer, followed by a docking motion sequence |

### 1.4 Planned functions

- Robust, command-following walking (replacing the robot's fixed action frames)
- Obstacle detection and path planning in a known map
- Final approach, turn-around and docking on a small charging contact

### 1.5 Expected final results

<!-- TODO: concrete end-of-term targets, e.g. "robot walks from any start pose in the room to the dock and docks successfully in X of N trials". -->

---

## 2. Background and Technologies Studied

### 2.1 Robot platform: Hiwonder TonyPi

- 18 DOF: 3 per arm (shoulder_pitch, upperarm_roll, elbow, with no wrist),
  5 per leg (hip_roll, hip_pitch, knee, ankle_pitch, ankle_roll), and 2 in the
  head (neck_yaw, head_pitch). The joint layout was confirmed on the real robot
  with a wiggle test.
- Bus servos report position as a pulse from 0 to 1000 over a 240° sweep,
  confirmed in the Hiwonder SDK (`ros_robot_controller_sdk.py`).
- Onboard IMU (6-axis) and a gamepad interface (`hiwonder.Board.get_gamepad`).
- The stock software walks using **fixed, pre-defined action frames**: there is
  no feedback locomotion controller.

### 2.2 Physics simulation: MuJoCo

- The robot model is built from the URDF (kinematic source of truth) and
  converted to MJCF. We then hand-add position actuators, joint defaults and an
  IMU site (accelerometer and gyroscope).
- Visual meshes are real STLs extracted from the rigged Blender model. Collision
  shapes are kept as primitives for simulation speed.
- The flat-ground scene adds a floor, lighting and a `home` standing keyframe.

### 2.3 Reinforcement learning

- **Gymnasium** environment API: we define `TonyPiFlat-v0`.
- **PPO (Proximal Policy Optimization)** from **Stable-Baselines3**, with an
  MLP policy, parallel environments (`SubprocVecEnv`) and observation/reward
  normalization (`VecNormalize`).
- **Sim-to-real techniques**: we restrict observations to what the hardware can
  measure, simulate sensor quantization, latency, noise and bias, and randomize
  the velocity command.

### 2.4 Model Predictive Control (MPC)

> **TODO:** summarize the MPC formulation that was studied (model, horizon,
> cost, solver, and whether it uses a simplified model such as LIPM/ZMP or the
> full dynamics).

### 2.5 Perception and path planning

- **Object detection** for obstacles and the dock.
  > **TODO:** name the detector (e.g. YOLO variant), the dataset and the classes.
- **Path planning**: candidate algorithms are under evaluation.
  > **TODO:** list the candidates being compared (e.g. A*, RRT/RRT*, D* Lite,
  > potential fields) and the selection criteria.
- **Environment modeling**: a map of the known environment.
  > **TODO:** describe the map representation (occupancy grid, simulated scene, etc.).

### 2.6 Software stack

| Component | Tool |
|---|---|
| Simulation | MuJoCo ≥ 3.2 |
| RL environment | Gymnasium ≥ 1.0 |
| RL algorithm | Stable-Baselines3 PPO, PyTorch (CUDA 12.1) |
| Logging | TensorBoard, `sim/scripts/plot_rewards.py` |
| Environment and dependencies | Python 3.12, uv |
| Headless training | Docker + NVIDIA GPU, MuJoCo with `MUJOCO_GL=osmesa` |

### 2.7 System architecture

> **TODO (Figure 2):** add a block diagram of the pipeline:
> Camera → Detection → Localization / Map → Path Planner → velocity command
> `(vx, vy, yaw)` → Locomotion policy → servo targets → Robot, plus a Docking
> controller that takes over near the dock.

---

## 3. Progress to Midterm

### 3.1 Problem 1: Locomotion (main focus so far)

**Motivation.** The robot's current walking is a rigid playback of pre-defined
frames, with no balance feedback. As a result, it walks poorly and cannot adapt
to the varied situations the charging task requires.

> **TODO (Video 1):** demo of the stock rigid walking gait.
> **TODO (Video 2):** failure case when noise or disturbance is introduced into
> the rigid walking motion.

**Approach.** We compare two locomotion strategies, **RL** and **MPC**, to
decide which one to use on the robot.

> **TODO:** detailed comparison of RL vs. MPC (setup, results, reason for the
> final choice).

**Completed so far (RL track):**

- Built the simulation model from the URDF (`sim/description/`), with an
  18-DOF actuator layout that matches the real robot and real visual meshes.
- Implemented the Gymnasium environment `TonyPiFlat-v0`
  (`sim/envs/flat_env.py`):
  - Control rate 50 Hz (physics timestep 0.002 s × frame skip 10).
  - **Observation (45-D)** uses only quantities the real robot can measure:
    18 servo angles, 18 finite-difference servo velocities, 6 IMU values, and
    the 3-D velocity command.
  - **Action** is a position target for each of the 18 servos.
  - **Command-conditioned**: a velocity command `(vx, vy, yaw_rate)` is
    randomized on reset and resampled every 200 steps. This matches how the
    navigation layer, or the robot's own gamepad, will drive the robot.
  - **Reward**: velocity tracking (exponential kernels on vx, vy and yaw
    rate), leg-activity and left/right hip-alternation bonuses, and
    upright, height and alive terms, minus penalties for roll/pitch rate,
    actuator effort, action rate, arm/head posture and joint limits.
  - **Termination**: the episode ends when pelvis height leaves
    0.15–0.35 m or body tilt exceeds 0.75 rad.
  - **Sim-to-real realism**: servo readings are quantized to 1000 pulses over
    240°, sensor reads are delayed by one control step, and the IMU has
    Gaussian noise plus a fixed bias drawn per episode.
- PPO training pipeline (`sim/train/ppo.py`, `sim/scripts/train_ppo.py`), with
  YAML configs, checkpointing, periodic evaluation, best-model saving,
  resuming from a checkpoint, and Dockerized GPU training.
- Tools for checking results: an interactive viewer (`eval_policy.py`),
  keyboard teleoperation of the trained policy (`teleop_policy.py`), and reward
  curve plotting (`plot_rewards.py`).

### 3.2 Problem 2: Navigation and obstacle avoidance

- The planned approach uses object detection to perceive obstacles and the
  dock, then plans a path through the known environment.
- Path planning is currently being tested in a **simulation environment**, and
  we have some early results.
  > **TODO:** describe these results.
- Not done yet: modeling the real known environment for our setup so that the
  planner can run on it.
- The path-planning algorithm has **not been chosen yet**.

### 3.3 Problem 3: Turning around and docking

No solution yet.

> **TODO:** proposed approach for the final approach, turn-around and docking.
> Options to consider: visual servoing on a fiducial marker on the dock, a
> scripted or learned docking motion, a mechanical funnel or guide on the dock
> to tolerate misalignment, or a dedicated RL docking policy.

---

## 4. Current Experimental Results

### 4.1 PPO locomotion in simulation

Training configuration (`configs/ppo_flat.yaml`):

| Parameter | Value |
|---|---|
| Total timesteps | 5,000,000 |
| Parallel envs | 8 |
| n_steps / batch size / epochs | 2048 / 4096 / 10 |
| Learning rate | 3e-4 |
| γ / GAE λ / clip | 0.99 / 0.95 / 0.2 |
| Policy network | MLP [512, 512] |
| Normalization | VecNormalize (observations and rewards) |
| Episode length | 1000 steps (20 s) |

> **TODO:** add reward curves (TensorBoard or `plot_rewards.py`), episode
> length, and velocity-tracking error vs. commanded velocity.
> **TODO (Video 3):** trained policy walking in MuJoCo and following keyboard
> commands.

### 4.2 RL vs. MPC comparison

> **TODO:** table comparing the two approaches (tracking error, robustness to
> pushes and noise, compute cost, ease of sim-to-real transfer) and the reason
> for the chosen approach.

### 4.3 Path planning in simulation

> **TODO:** results.

### 4.4 Open issues

- Actuator gains (kp/kv) and joint damping, armature and friction are
  placeholders, not identified from the real servos.
- IMU noise, bias and latency values are placeholders, not measured.
- Foot-contact sensing is not simulated.
- The servo calibration from pulses to angles (servo ID, zero offset,
  direction and range) still has to be measured on our robot, because the
  upstream code does not map `Servo1`–`Servo18` to anatomical joints.

---

## 5. Optimization and Deployment on the Real Robot

> **TODO / planned:**
> - Export the policy (PyTorch, then ONNX or TorchScript) and include the
>   VecNormalize statistics.
> - Run inference on the robot's onboard computer: measure latency and memory
>   and confirm it fits the 50 Hz control loop.
> - Build a servo calibration layer that converts between pulses and radians
>   in both directions.
> - Use system identification to fit actuator gains and sensor noise, then
>   retrain the policy.
> - Optimize the detection model for the edge device (quantization or a
>   smaller model).

---

## 6. Plan for the Second Half of the Term

| Period | Task |
|---|---|
| **TODO** | Finish the RL vs. MPC comparison and pick the locomotion controller |
| **TODO** | Calibrate the servos, identify actuator parameters, deploy the policy on the real robot |
| **TODO** | Model the known environment and select the path-planning algorithm |
| **TODO** | Integrate detection, planner and locomotion (velocity commands) |
| **TODO** | Design and test the turn-around and docking strategy |
| **TODO** | End-to-end self-charging trials, final report and demo video |

---

## 7. Demo Videos (planned)

1. The stock rigid walking gait, and its failure under noise
2. The PPO policy walking in MuJoCo with keyboard teleoperation
3. **TODO:** path planning in simulation
4. **TODO:** the policy running on the real robot
