"""Leg inverse kinematics on the MuJoCo model of TonyPi.

Each leg has 5 joints (hip roll, hip pitch, knee, ankle pitch, ankle roll), which is
exactly enough to place the foot-body origin (3 constraints) and keep the sole flat
(roll and pitch, 2 constraints); foot yaw follows the pelvis because there is no
hip-yaw joint. We solve the 5x5 problem per leg with damped least squares on the
model's Jacobians, warm-started from the previous solution, on a private MjData so the
simulation state is never touched. The same code runs on the robot (MuJoCo only).
"""
from __future__ import annotations

import mujoco
import numpy as np

LEG_JOINTS = ("hip_roll", "hip_pitch", "knee", "ankle_pitch", "ankle_roll")


class LegIK:
    def __init__(self, model: mujoco.MjModel, damping: float = 1e-4, iters: int = 20, tol: float = 1e-5):
        self.m = model
        self.d = mujoco.MjData(model)
        self.damping, self.iters, self.tol = damping, iters, tol
        self.pelvis = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
        self.base = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "base_link")
        # pelvis position in the base_link frame (base_link carries the free joint)
        self.pelvis_offset = model.body_pos[self.pelvis].copy()
        self.foot, self.qadr, self.dadr, self.range = {}, {}, {}, {}
        for side in ("l", "r"):
            self.foot[side] = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{side}_foot")
            jids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"{side}_{j}") for j in LEG_JOINTS]
            self.qadr[side] = np.array([model.jnt_qposadr[j] for j in jids])
            self.dadr[side] = np.array([model.jnt_dofadr[j] for j in jids])
            self.range[side] = model.jnt_range[jids].copy()
        mujoco.mj_resetData(model, self.d)

    def _set_base(self, pelvis_pos):
        self.d.qpos[0:3] = np.asarray(pelvis_pos) - self.pelvis_offset
        self.d.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]

    def solve(self, pelvis_pos, feet: dict) -> dict:
        """pelvis_pos: world xyz of the (upright) pelvis; feet: {'l': xyz, 'r': xyz}
        world targets for the foot-body origins. Returns {'l': q5, 'r': q5}."""
        m, d = self.m, self.d
        self._set_base(pelvis_pos)
        jacp, jacr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
        for _ in range(self.iters):
            mujoco.mj_kinematics(m, d)
            mujoco.mj_comPos(m, d)
            worst = 0.0
            for side, target in feet.items():
                b = self.foot[side]
                e_pos = np.asarray(target) - d.xpos[b]
                # sole flat: foot z axis should equal world z; error as a small rotation
                z_axis = d.xmat[b].reshape(3, 3)[:, 2]
                e_rot = np.cross(z_axis, [0.0, 0.0, 1.0])[:2]
                err = np.concatenate([e_pos, e_rot])
                worst = max(worst, float(np.abs(err).max()))
                mujoco.mj_jacBody(m, d, jacp, jacr, b)
                cols = self.dadr[side]
                jac = np.vstack([jacp[:, cols], jacr[:2, cols]])
                dq = np.linalg.solve(jac.T @ jac + self.damping * np.eye(5), jac.T @ err)
                qa = self.qadr[side]
                lo, hi = self.range[side][:, 0], self.range[side][:, 1]
                d.qpos[qa] = np.clip(d.qpos[qa] + dq, lo, hi)
            if worst < self.tol:
                break
        mujoco.mj_kinematics(m, d)
        mujoco.mj_comPos(m, d)
        return {side: d.qpos[self.qadr[side]].copy() for side in ("l", "r")}

    def com_offset(self) -> np.ndarray:
        """Whole-body CoM minus pelvis position at the last solved pose (world frame)."""
        return self.d.subtree_com[self.base] - self.d.xpos[self.pelvis]

    def set_upper_body(self, qpos_by_joint: dict):
        for name, val in qpos_by_joint.items():
            j = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_JOINT, name)
            self.d.qpos[self.m.jnt_qposadr[j]] = val
