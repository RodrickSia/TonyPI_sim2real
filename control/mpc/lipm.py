"""Linear Inverted Pendulum (LIPM) model predictive control of the centre of mass.

Per horizontal axis the CoM is a point mass at constant height z_c:

    x_k = [c, c_dot, c_ddot],   x_{k+1} = A x_k + B u_k   (u = CoM jerk)
    p_k = c_k - (z_c / g) c_ddot_k                         (zero-moment point)

Every control step we minimise, over a horizon of N steps,

    sum_k  q * (p_k - p_ref_k)^2 + r * u_k^2

which is an unconstrained QP. Condensing the dynamics (Wieber 2006) gives a closed
form, so the gain matrix is computed once and each step costs one matrix-vector
product. Only the first jerk is applied, then the problem is solved again from the
new state (receding horizon). With r small, this is equivalent to Kajita's ZMP
preview control.
"""
from __future__ import annotations

import numpy as np

GRAVITY = 9.81


class LipmMpc:
    def __init__(self, z_c: float, dt: float = 0.02, horizon: int = 80,
                 q_zmp: float = 1.0, r_jerk: float = 1e-6):
        self.z_c, self.dt, self.N = z_c, dt, horizon
        self.A = np.array([[1.0, dt, dt * dt / 2.0],
                           [0.0, 1.0, dt],
                           [0.0, 0.0, 1.0]])
        self.B = np.array([dt ** 3 / 6.0, dt * dt / 2.0, dt])
        self.C = np.array([1.0, 0.0, -z_c / GRAVITY])

        # Condensed prediction: P = Px x0 + Pu U over the horizon
        n = horizon
        px = np.zeros((n, 3))
        pu = np.zeros((n, n))
        a_pow = np.eye(3)
        for i in range(n):
            a_pow = self.A @ a_pow                      # A^(i+1)
            px[i] = self.C @ a_pow
            for j in range(i + 1):
                pu[i, j] = self.C @ np.linalg.matrix_power(self.A, i - j) @ self.B
        self.Px, self.Pu = px, pu
        h = q_zmp * pu.T @ pu + r_jerk * np.eye(n)
        # U* = -H^-1 Pu^T q (Px x0 - P_ref);  we only need the first row
        self.gain = np.linalg.solve(h, q_zmp * pu.T)[0]   # (N,)

    def step(self, x: np.ndarray, zmp_ref: np.ndarray) -> tuple[np.ndarray, float]:
        """One receding-horizon step for one axis.

        x: current state [c, c_dot, c_ddot]; zmp_ref: (N,) reference ZMP over the horizon.
        Returns (next state, planned ZMP now).
        """
        u0 = -self.gain @ (self.Px @ x - zmp_ref)
        x_next = self.A @ x + self.B * u0
        return x_next, float(self.C @ x_next)

    def zmp(self, x: np.ndarray) -> float:
        return float(self.C @ x)
