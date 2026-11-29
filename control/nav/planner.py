"""Grid A* planner and move chooser for navigating a known room with the MPC.

The room is known in advance: its size and the obstacle boxes. We rasterise it into
an occupancy grid, inflate obstacles by the robot's radius, and run A* from the
robot to the goal. Every decision period the chooser looks a short distance along
the path and picks the move whose direction best matches it. Each move becomes a
velocity command for the MPC.

The MPC cannot turn yet (no hip-yaw joint), so the moves are the translations of the
robot's built-in move set: forward, back, step left, step right and stand.
"""
from __future__ import annotations

import heapq
from dataclasses import dataclass

import numpy as np

# move name -> MPC velocity command (vx, vy) in the robot frame, m/s
MOVES = {
    "stand": (0.0, 0.0),
    "forward": (0.10, 0.0),
    "back": (-0.06, 0.0),
    "left": (0.0, 0.05),
    "right": (0.0, -0.05),
}


@dataclass
class Box:
    """Axis-aligned obstacle: centre (x, y) and half sizes (hx, hy), metres."""
    x: float
    y: float
    hx: float
    hy: float


class GridMap:
    def __init__(self, xlim, ylim, boxes, resolution=0.02, inflate=0.18):
        self.x0, self.y0 = xlim[0], ylim[0]
        self.res = resolution
        self.nx = int(np.ceil((xlim[1] - xlim[0]) / resolution))
        self.ny = int(np.ceil((ylim[1] - ylim[0]) / resolution))
        xs = self.x0 + (np.arange(self.nx) + 0.5) * resolution
        ys = self.y0 + (np.arange(self.ny) + 0.5) * resolution
        gx, gy = np.meshgrid(xs, ys, indexing="ij")
        occ = np.zeros((self.nx, self.ny), dtype=bool)
        for b in boxes:
            # distance from each cell to the box, compared with the robot radius
            dx = np.maximum(np.abs(gx - b.x) - b.hx, 0.0)
            dy = np.maximum(np.abs(gy - b.y) - b.hy, 0.0)
            occ |= np.hypot(dx, dy) < inflate
        # room walls
        edge = int(np.ceil(inflate / resolution))
        occ[:edge, :] = occ[-edge:, :] = True
        occ[:, :edge] = occ[:, -edge:] = True
        self.occ = occ

    def cell(self, xy):
        i = int((xy[0] - self.x0) / self.res)
        j = int((xy[1] - self.y0) / self.res)
        return min(max(i, 0), self.nx - 1), min(max(j, 0), self.ny - 1)

    def point(self, ij):
        return np.array([self.x0 + (ij[0] + 0.5) * self.res, self.y0 + (ij[1] + 0.5) * self.res])

    def free(self, xy) -> bool:
        return not self.occ[self.cell(xy)]

    def nearest_free(self, ij):
        if not self.occ[ij]:
            return ij
        free = np.argwhere(~self.occ)
        k = np.argmin(((free - np.array(ij)) ** 2).sum(1))
        return tuple(free[k])

    def astar(self, start_xy, goal_xy):
        """List of world points from start to goal, or None if unreachable."""
        s, g = self.nearest_free(self.cell(start_xy)), self.nearest_free(self.cell(goal_xy))
        steps = [(1, 0, 1.0), (-1, 0, 1.0), (0, 1, 1.0), (0, -1, 1.0),
                 (1, 1, 2 ** 0.5), (1, -1, 2 ** 0.5), (-1, 1, 2 ** 0.5), (-1, -1, 2 ** 0.5)]
        h = lambda c: np.hypot(c[0] - g[0], c[1] - g[1])
        openq, came, cost = [(h(s), s)], {s: None}, {s: 0.0}
        while openq:
            _, c = heapq.heappop(openq)
            if c == g:
                path = []
                while c is not None:
                    path.append(self.point(c))
                    c = came[c]
                return path[::-1]
            for di, dj, w in steps:
                n = (c[0] + di, c[1] + dj)
                if not (0 <= n[0] < self.nx and 0 <= n[1] < self.ny) or self.occ[n]:
                    continue
                nc = cost[c] + w
                if nc < cost.get(n, np.inf):
                    cost[n], came[n] = nc, c
                    heapq.heappush(openq, (nc + h(n), n))
        return None


class MoveChooser:
    """Picks the next move from the robot pose and an A* path to the goal."""

    def __init__(self, gridmap: GridMap, goal_xy, lookahead=0.15, arrive=0.12, probe=0.12):
        self.map, self.goal = gridmap, np.asarray(goal_xy, dtype=float)
        self.lookahead, self.arrive, self.probe = lookahead, arrive, probe
        self.path = None

    def choose(self, xy, yaw) -> str:
        xy = np.asarray(xy, dtype=float)
        if np.linalg.norm(self.goal - xy) < self.arrive:
            return "stand"
        self.path = self.map.astar(xy, self.goal)        # re-plan from the current pose
        if self.path is None:
            return "stand"
        pts = np.array(self.path)
        d = np.linalg.norm(pts - xy, axis=1)
        k = int(np.argmin(d))
        along = np.cumsum(np.r_[0.0, np.linalg.norm(np.diff(pts[k:], axis=0), axis=1)])
        target = pts[k + min(int(np.searchsorted(along, self.lookahead)), len(along) - 1)]
        if np.linalg.norm(target - xy) < 1e-6:
            target = self.goal
        world = target - xy
        c, s = np.cos(yaw), np.sin(yaw)
        body = np.array([c * world[0] + s * world[1], -s * world[0] + c * world[1]])
        body /= np.linalg.norm(body) + 1e-9
        best, score = "stand", -np.inf
        if not self.map.free(xy):
            return self._escape(xy, c, s)
        for name, (vx, vy) in MOVES.items():
            if name == "stand":
                continue
            v = np.array([vx, vy]) / np.hypot(vx, vy)
            # reject moves that would step into the obstacle margin; if the robot is
            # already inside it, only allow moves that do not go deeper
            ahead = xy + self.probe * np.array([c * v[0] - s * v[1], s * v[0] + c * v[1]])
            if not self.map.free(ahead):
                continue
            sc = body @ v
            if sc > score:
                best, score = name, sc
        return best

    def _escape(self, xy, c, s) -> str:
        """Inside the obstacle margin: take the move that reaches free space soonest."""
        best, dist = "back", np.inf
        for name, (vx, vy) in MOVES.items():
            if name == "stand":
                continue
            v = np.array([vx, vy]) / np.hypot(vx, vy)
            w = np.array([c * v[0] - s * v[1], s * v[0] + c * v[1]])
            for k in range(1, 15):
                if self.map.free(xy + 0.02 * k * w):
                    if k < dist:
                        best, dist = name, k
                    break
        return best
