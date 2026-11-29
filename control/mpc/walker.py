"""MPC walking controller: velocity command in, 18 joint targets out (50 Hz).

Pipeline per control tick:
  1. gait scheduler -> footsteps, swing-foot targets, ZMP reference over the horizon
  2. LIPM MPC (x and y) -> next CoM position
  3. pelvis = CoM - CoM offset; leg IK -> 10 leg joint angles; arms/head fixed
  4. IMU stabiliser: body tilt and gyro rate are fed back to the ankle and hip
     joints (PD), which shifts the real ZMP to counter disturbances. It only needs
     the IMU, so it runs unchanged on the robot.
  5. optional foot placement (k_step > 0): shift the swing foot toward the capture
     point estimated from the IMU. Off by default: in tests it helped slightly
     against 15 N pushes but made the robot trip on uneven ground.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import mujoco
import numpy as np

from .gait import GaitParams, GaitScheduler
from .leg_ik import LEG_JOINTS, LegIK
from .lipm import LipmMpc


@dataclass
class WalkerParams:
    dt: float = 0.02               # control period (s)
    horizon: int = 80              # MPC horizon (steps) -> 1.6 s
    pelvis_height: float = 0.245   # crouched pelvis height (m); straight legs = 0.268
    r_jerk: float = 1e-6
    stabilizer: bool = True
    k_tilt: float = 0.5            # ankle/hip correction per rad of body tilt
    k_rate: float = 0.15           # ... per rad/s of body rate
    max_correction: float = 0.25   # rad
    pitch_sign: float = 1.0        # joint direction of the correction (set from tests)
    roll_sign: float = 1.0
    k_step: float = 0.0            # foot placement: landing shift per m of capture-point error
    max_step_shift: float = 0.03   # m
    step_sign: float = 1.0
    gait: GaitParams = field(default_factory=GaitParams)


def _tilt(quat) -> tuple[float, float]:
    """Body roll and pitch (rad) from the IMU orientation quaternion (w, x, y, z)."""
    rot = np.zeros(9)
    mujoco.mju_quat2Mat(rot, np.asarray(quat, dtype=float))
    rot = rot.reshape(3, 3)
    return float(np.arctan2(rot[2, 1], rot[2, 2])), float(np.arcsin(np.clip(-rot[2, 0], -1.0, 1.0)))


class MpcWalker:
    def __init__(self, model: mujoco.MjModel, params: WalkerParams | None = None, start_xy=(0.0, 0.0)):
        self.p = params or WalkerParams()
        self.m = model
        self.ik = LegIK(model)
        self.gait = GaitScheduler(self.p.gait, start_xy)
        self.act_names = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, a) for a in range(model.nu)]
        self.act_index = {n: a for a, n in enumerate(self.act_names)}

        # standing pose: feet under the hips, pelvis crouched -> CoM offset and height
        x0, y0 = start_xy
        pel = np.array([x0, y0, self.p.pelvis_height])
        feet0 = {"l": [x0, y0 + self.p.gait.foot_y, 0.0], "r": [x0, y0 - self.p.gait.foot_y, 0.0]}
        for _ in range(3):
            self.ik.solve(pel, feet0)
        self.com_off = self.ik.com_offset()
        self.z_c = self.p.pelvis_height + self.com_off[2]
        self.mpc = LipmMpc(self.z_c, self.p.dt, self.p.horizon, r_jerk=self.p.r_jerk)
        com0 = pel + self.com_off
        self.state = {0: np.array([com0[0], 0.0, 0.0]), 1: np.array([com0[1], 0.0, 0.0])}
        self.t = 0.0
        self.last = {"zmp_ref": com0[:2].copy(), "zmp_plan": com0[:2].copy(), "com": com0.copy()}

    # ------------------------------------------------------------------ helpers
    def joint_targets(self, legs: dict) -> np.ndarray:
        q = np.zeros(self.m.nu)
        for side in ("l", "r"):
            for k, j in enumerate(LEG_JOINTS):
                q[self.act_index[f"{side}_{j}"]] = legs[side][k]
        return q

    def stand_pose(self) -> np.ndarray:
        """Joint targets of the initial crouched stand (use to initialise the robot)."""
        x, y = self.state[0][0], self.state[1][0]
        pel = np.array([x, y, 0.0]) - self.com_off * [1, 1, 0]
        pel[2] = self.p.pelvis_height
        f = self.gait.feet(0.0)["pos"]
        return self.joint_targets(self.ik.solve(pel, {"l": f[1], "r": f[-1]}))

    # ------------------------------------------------------------------ main tick
    def _stabilize(self, legs: dict, imu) -> dict:
        quat, gyro = imu
        roll, pitch = _tilt(quat)
        p = self.p
        lim = p.max_correction
        d_pitch = np.clip(p.pitch_sign * (p.k_tilt * pitch + p.k_rate * gyro[1]), -lim, lim)
        d_roll = np.clip(p.roll_sign * (p.k_tilt * roll + p.k_rate * gyro[0]), -lim, lim)
        out = {}
        for side in ("l", "r"):
            q = legs[side].copy()
            q[3] += d_pitch          # ankle pitch
            q[4] += d_roll           # ankle roll
            q[0] += d_roll           # hip roll
            out[side] = q
        return out

    def _capture_offset(self, imu) -> np.ndarray:
        """Landing shift from the IMU: body tilt and tilt rate give the CoM's offset and
        velocity relative to the feet; step toward the capture point c + c_dot/omega."""
        quat, gyro = imu
        roll, pitch = _tilt(quat)
        omega = np.sqrt(9.81 / self.z_c)
        dx = self.z_c * (pitch + gyro[1] / omega)
        dy = -self.z_c * (roll + gyro[0] / omega)
        shift = self.p.step_sign * self.p.k_step * np.array([dx, dy])
        return np.clip(shift, -self.p.max_step_shift, self.p.max_step_shift)

    def step(self, cmd_vx: float, cmd_vy: float, imu=None) -> np.ndarray:
        """Advance one control period. imu: optional (quaternion wxyz, gyro xyz)."""
        self.gait.set_command(cmd_vx, cmd_vy)
        self.gait.commit(self.t)
        ref = self.gait.zmp_preview(self.t, self.p.dt, self.p.horizon)   # (N, 2)

        zmp_plan = np.zeros(2)
        for ax in (0, 1):
            self.state[ax], zmp_plan[ax] = self.mpc.step(self.state[ax], ref[:, ax])
        self.t += self.p.dt

        com = np.array([self.state[0][0], self.state[1][0], self.z_c])
        pelvis = com - self.com_off
        pelvis[2] = self.p.pelvis_height
        if self.p.k_step > 0 and imu is not None:
            self.gait.set_swing_offset(self.t, self._capture_offset(imu))
        f = self.gait.feet(self.t)
        legs = self.ik.solve(pelvis, {"l": f["pos"][1], "r": f["pos"][-1]})
        self.com_off[:2] = self.ik.com_offset()[:2]     # track arm/leg mass shifts
        if self.p.stabilizer and imu is not None:
            legs = self._stabilize(legs, imu)
        self.last = {"zmp_ref": ref[0], "zmp_plan": zmp_plan, "com": com, "feet": f}
        return self.joint_targets(legs)
