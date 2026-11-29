"""Footstep and ZMP-reference scheduler driven by a velocity command.

Timeline: after a short stand, the robot repeats steps of length T = T_ds + T_ss.
Step i starts with double support (ZMP slides from the previous stance foot to
stance foot i), then single support on foot i while the other foot swings from its
previous position to footstep i+1.

Footsteps are the foot-body origins in the world frame (the ZMP target on each foot
is the sole centre, see `zmp_offset`). Footsteps up to the current swing target are
fixed; later ones are re-planned every tick from the latest command, so the command
can change at any time.

TonyPi's legs have no hip-yaw joint, so this planner handles forward and sideways
velocity; turning (omega_z) is not supported.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class GaitParams:
    t_ss: float = 0.32          # single support (s)
    t_ds: float = 0.08          # double support (s)
    t_stand: float = 0.6        # initial stand before the first step (s)
    foot_y: float = 0.04        # lateral foot-body offset from the body centre line (m); hips are at 0.033
    step_height: float = 0.018  # swing foot clearance (m)
    max_step_x: float = 0.06    # per-step limits (m)
    max_step_y: float = 0.02
    min_width: float = 0.07     # minimum lateral distance between the feet (m)
    zmp_offset_y: float = 0.006  # ZMP target, outward from the foot-body origin (m)
    zmp_offset_x: float = 0.0015

    @property
    def t_step(self) -> float:
        return self.t_ss + self.t_ds


class GaitScheduler:
    LEFT, RIGHT = +1, -1

    def __init__(self, params: GaitParams, start_xy=(0.0, 0.0)):
        self.p = params
        x0, y0 = start_xy
        # stance[i] = (side, x, y); index -1 is the initial left foot, 0 the initial right
        self.fixed = [(self.LEFT, x0, y0 + params.foot_y), (self.RIGHT, x0, y0 - params.foot_y)]
        self.cmd = np.zeros(2)

    # ------------------------------------------------------------------ footsteps
    def _next_step(self, prev):
        side, x, y = prev
        nside = -side
        vx, vy = self.cmd
        dx = float(np.clip(vx * self.p.t_step, -self.p.max_step_x, self.p.max_step_x))
        dy = float(np.clip(vy * self.p.t_step, -self.p.max_step_y, self.p.max_step_y))
        ny = y + nside * 2 * self.p.foot_y + dy
        # keep the feet apart: the new foot must stay on its own side
        if nside * (ny - y) < self.p.min_width:
            ny = y + nside * self.p.min_width
        return (nside, x + dx, ny)

    def stance(self, i: int, plan: list):
        """Stance footstep i (i >= -1) from the fixed + planned list."""
        return plan[i + 1]

    def _plan(self, upto: int) -> list:
        plan = list(self.fixed)
        while len(plan) < upto + 2:
            plan.append(self._next_step(plan[-1]))
        return plan

    def set_command(self, vx: float, vy: float):
        self.cmd = np.array([vx, vy], dtype=float)

    def step_index(self, t: float) -> tuple[int, float]:
        """(step i, time within the step); i = -1 during the initial stand."""
        if t < self.p.t_stand:
            return -1, t
        k = (t - self.p.t_stand) / self.p.t_step
        i = int(np.floor(k))
        return i, (k - i) * self.p.t_step

    def commit(self, t: float):
        """Fix footsteps up to the current swing target (stance i+1)."""
        i, _ = self.step_index(t)
        plan = self._plan(i + 1)
        need = i + 3  # entries -1..i+1
        if len(self.fixed) < need:
            self.fixed = plan[:need]

    def set_swing_offset(self, t: float, offset_xy, latest_phase: float = 0.7):
        """Shift the current swing foot's landing point by offset_xy (world, m) from its
        planned position; ignored late in the swing so the foot can still land."""
        i, tau = self.step_index(t)
        if i < 0 or tau < self.p.t_ds or (tau - self.p.t_ds) / self.p.t_ss > latest_phase:
            return
        k = i + 2                                   # list index of stance i+1
        if k >= len(self.fixed):
            return
        if not hasattr(self, "_nominal") or self._nominal[0] != k:
            self._nominal = (k, self.fixed[k])
        side, x, y = self._nominal[1]
        y_new = y + offset_xy[1]
        prev_y = self.fixed[k - 1][2]
        if side * (y_new - prev_y) < self.p.min_width:       # never cross the feet
            y_new = prev_y + side * self.p.min_width
        self.fixed[k] = (side, x + offset_xy[0], y_new)

    # ------------------------------------------------------------------ references
    def _zmp_point(self, fs) -> np.ndarray:
        side, x, y = fs
        return np.array([x + self.p.zmp_offset_x, y + side * self.p.zmp_offset_y])

    def zmp_ref(self, t: float, plan: list) -> np.ndarray:
        i, tau = self.step_index(t)
        if i < 0:
            a, b = self._zmp_point(plan[0]), self._zmp_point(plan[1])
            return (a + b) / 2.0
        cur = self._zmp_point(self.stance(i, plan))
        if tau < self.p.t_ds:
            prev = (self._zmp_point(plan[0]) + self._zmp_point(plan[1])) / 2.0 if i == 0 \
                else self._zmp_point(self.stance(i - 1, plan))
            s = tau / self.p.t_ds
            return (1 - s) * prev + s * cur
        return cur

    def zmp_preview(self, t: float, dt: float, n: int) -> np.ndarray:
        """(n, 2) ZMP reference for t+dt, ..., t+n*dt."""
        i_end, _ = self.step_index(t + n * dt)
        plan = self._plan(max(i_end, 0) + 1)
        return np.array([self.zmp_ref(t + (k + 1) * dt, plan) for k in range(n)])

    def feet(self, t: float) -> dict:
        """World foot-body targets {LEFT: xyz, RIGHT: xyz} and the stance side."""
        i, tau = self.step_index(t)
        plan = self._plan(max(i, 0) + 1)
        if i < 0:
            pos = {fs[0]: np.array([fs[1], fs[2], 0.0]) for fs in plan[:2]}
            return {"pos": pos, "stance": 0, "phase": 0.0}
        st = self.stance(i, plan)
        prev = self.stance(i - 1, plan)        # swing foot lift-off position
        nxt = self.stance(i + 1, plan)         # swing foot landing position
        pos = {st[0]: np.array([st[1], st[2], 0.0])}
        if tau < self.p.t_ds:
            pos[prev[0]] = np.array([prev[1], prev[2], 0.0])
            return {"pos": pos, "stance": 0, "phase": 0.0}
        s = (tau - self.p.t_ds) / self.p.t_ss       # 0..1 through the swing
        blend = 0.5 - 0.5 * np.cos(np.pi * s)        # smooth start/stop
        xy = (1 - blend) * np.array(prev[1:]) + blend * np.array(nxt[1:])
        z = self.p.step_height * np.sin(np.pi * s)
        pos[prev[0]] = np.array([xy[0], xy[1], z])
        return {"pos": pos, "stance": st[0], "phase": s}
