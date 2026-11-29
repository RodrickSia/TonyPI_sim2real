#!/usr/bin/env python3
"""Closed-loop test: A* move chooser (control/nav) driving the MPC walker (control/mpc).

Every 0.4 s the chooser re-plans an A* path on the known map and picks a move
(forward, back, step left, step right, stand); the MPC turns it into joint targets
at 50 Hz. Four rooms x three conditions, several random starts each:

  rooms:      open, wall (detour around one end), gap (pass a 0.5 m opening),
              scatter (four boxes)
  conditions: flat floor, 0.5 cm random bumps over the whole room, an 8 N side push

Localisation is not solved yet, so the chooser reads the robot's true position and
yaw from the simulator; the MPC itself still only uses the command and the IMU.

Outputs (in --out-dir): nav_mpc_metrics.json, nav_mpc_paths.png, nav_mpc_<room>.mp4

Usage:
    MUJOCO_GL=egl uv run python -I sim/scripts/nav_mpc_test.py
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from control.mpc import MpcWalker, WalkerParams  # noqa: E402
from control.nav import MOVES, Box, GridMap, MoveChooser  # noqa: E402
from mpc_walk_test import PUSH_DURATION, MpcSim, save_video  # noqa: E402

XLIM, YLIM = (-0.4, 2.2), (-0.8, 0.8)
GOAL = (1.8, 0.0)
ROOMS = {
    "open": [],
    "wall": [Box(0.9, -0.25, 0.04, 0.55)],
    "gap": [Box(0.9, -0.525, 0.04, 0.275), Box(0.9, 0.525, 0.04, 0.275)],
    "scatter": [Box(0.6, 0.15, 0.08, 0.08), Box(0.9, -0.25, 0.08, 0.08),
                Box(1.25, 0.2, 0.08, 0.08), Box(1.45, -0.2, 0.08, 0.08)],
}
DECISION_S = 0.4
BLUE, ORANGE, RED, INK_MUTED = "#2a78d6", "#eb6834", "#d03b3b", "#52514e"


def yaw_of(d, body):
    r = d.xmat[body].reshape(3, 3)
    return float(np.arctan2(r[1, 0], r[0, 0]))


def run_episode(room, condition, start_xy, seed, params, max_time, record=False):
    boxes = ROOMS[room]
    terrain = 0.005 if condition == "bumps" else 0.0
    sim = MpcSim(params, terrain_height=terrain, seed=seed, boxes=boxes,
                 terrain_region=(XLIM[0] + 0.1, XLIM[1] - 0.1, YLIM[0] + 0.1, YLIM[1] - 0.1),
                 width=640, height=480)
    m, d = sim.model, sim.data
    walker = MpcWalker(m, params)
    sim.reset(walker, start_xy)
    gmap = GridMap(XLIM, YLIM, boxes)
    chooser = MoveChooser(gmap, GOAL)
    obs_geoms = {g for g in range(m.ngeom) if (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or "").startswith("obs_")}
    robot_root = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "base_link")
    rng = np.random.default_rng(seed)
    push_t = rng.uniform(5.0, 15.0) if condition == "push" else None
    push_dir = rng.choice([-1.0, 1.0])
    nsub = int(round(walker.p.dt / m.opt.timestep))
    ticks_per_decision = int(round(DECISION_S / walker.p.dt))

    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = [0.9, 0.0, 0.0]
    cam.distance, cam.azimuth, cam.elevation = 2.6, 90.0, -55.0
    renderer = mujoco.Renderer(m, height=480, width=640) if record else None
    frames, next_frame = [], 0.0

    t, move, fell_at, arrived_at, collided = 0.0, "stand", None, None, False
    path_xy, moves = [], []
    for k in range(int(max_time / walker.p.dt)):
        xy = d.xpos[sim.pelvis, :2].copy()
        if t >= 1.0 and k % ticks_per_decision == 0:
            move = chooser.choose(xy, yaw_of(d, sim.pelvis))
            moves.append(move)
            if move == "stand" and np.linalg.norm(np.array(GOAL) - xy) < chooser.arrive and arrived_at is None:
                arrived_at = t
        vx, vy = MOVES[move]
        d.ctrl[:] = walker.step(vx, vy, imu=sim.imu())
        for _ in range(nsub):
            d.xfrc_applied[sim.pelvis, :] = 0.0
            if push_t is not None and push_t <= t < push_t + PUSH_DURATION:
                d.xfrc_applied[sim.pelvis, 1] = 8.0 * push_dir
            mujoco.mj_step(m, d)
            t += m.opt.timestep
            if record and t >= next_frame:
                renderer.update_scene(d, camera=cam)
                frames.append(renderer.render())
                next_frame += 1 / 30
        for c in d.contact[:d.ncon]:
            g1, g2 = c.geom1, c.geom2
            if (g1 in obs_geoms and m.body_rootid[m.geom_bodyid[g2]] == robot_root) or \
               (g2 in obs_geoms and m.body_rootid[m.geom_bodyid[g1]] == robot_root):
                collided = True
        path_xy.append(xy)
        if fell_at is None and sim.fallen():
            fell_at = t
            break
        if arrived_at is not None and t > arrived_at + 1.0:
            break
    final_xy = d.xpos[sim.pelvis, :2]
    return {"room": room, "condition": condition, "start": list(map(float, start_xy)),
            "arrived": arrived_at is not None and fell_at is None, "time_s": arrived_at,
            "fell": fell_at is not None, "collided": collided,
            "final_dist_m": float(np.linalg.norm(np.array(GOAL) - final_xy)),
            "decisions": len(moves), "path": np.array(path_xy), "frames": frames}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out-dir", type=Path, default=REPO_ROOT / "docs" / "midterm_report" / "figures")
    p.add_argument("--starts", type=int, default=4, help="random starts per room and condition")
    p.add_argument("--max-time", type=float, default=80.0)
    p.add_argument("--rooms", nargs="+", default=list(ROOMS))
    p.add_argument("--conditions", nargs="+", default=["flat", "bumps", "push"])
    p.add_argument("--no-video", action="store_true")
    args = p.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    params = WalkerParams()

    rng = np.random.default_rng(0)
    results = []
    for room in args.rooms:
        gmap = GridMap(XLIM, YLIM, ROOMS[room])
        starts = []
        while len(starts) < args.starts:
            s = (rng.uniform(-0.15, 0.3), rng.uniform(-0.5, 0.5))
            if not gmap.occ[gmap.cell(s)]:
                starts.append(s)
        for cond in args.conditions:
            for i, s in enumerate(starts):
                r = run_episode(room, cond, s, seed=100 * i + 7, params=params, max_time=args.max_time)
                results.append(r)
                print(f"{room:8s} {cond:6s} start=({s[0]:+.2f},{s[1]:+.2f}) arrived={r['arrived']} "
                      f"t={r['time_s']} fell={r['fell']} collided={r['collided']} dist={r['final_dist_m']:.2f}",
                      flush=True)

    # summary table
    summary = {}
    for room in args.rooms:
        for cond in args.conditions:
            rs = [r for r in results if r["room"] == room and r["condition"] == cond]
            times = [r["time_s"] for r in rs if r["arrived"]]
            summary[f"{room}/{cond}"] = {
                "arrived": sum(r["arrived"] for r in rs), "runs": len(rs),
                "fell": sum(r["fell"] for r in rs), "collided": sum(r["collided"] for r in rs),
                "mean_time_s": float(np.mean(times)) if times else None}
    total = {"arrived": sum(r["arrived"] for r in results), "runs": len(results),
             "fell": sum(r["fell"] for r in results), "collided": sum(r["collided"] for r in results)}

    # path plot: one panel per room, flat-floor runs
    fig, axes = plt.subplots(1, len(args.rooms), figsize=(3.2 * len(args.rooms), 2.6), squeeze=False)
    for ax, room in zip(axes[0], args.rooms):
        for b in ROOMS[room]:
            ax.add_patch(plt.Rectangle((b.x - b.hx, b.y - b.hy), 2 * b.hx, 2 * b.hy, color=RED, alpha=0.8))
        for r in results:
            if r["room"] == room and r["condition"] == "flat":
                ax.plot(r["path"][:, 0], r["path"][:, 1], color=BLUE if r["arrived"] else ORANGE, lw=1.5)
                ax.plot(*r["path"][0], "o", color=INK_MUTED, ms=3)
        ax.plot(*GOAL, "*", color="#1a9e50", ms=12)
        ax.set(xlim=XLIM, ylim=YLIM, aspect="equal", title=room, xlabel="x (m)")
        ax.grid(alpha=0.3)
    axes[0][0].set_ylabel("y (m)")
    fig.tight_layout()
    fig.savefig(args.out_dir / "nav_mpc_paths.png", dpi=200)

    if not args.no_video:
        for room in args.rooms:
            r0 = next(r for r in results if r["room"] == room and r["condition"] == "flat")
            rec = run_episode(room, "flat", r0["start"], seed=7, params=params, max_time=args.max_time, record=True)
            save_video(rec["frames"], args.out_dir / f"nav_mpc_{room}.mp4")

    out = {"summary": summary, "total": total,
           "runs": [{k: v for k, v in r.items() if k not in ("path", "frames")} for r in results]}
    with open(args.out_dir / "nav_mpc_metrics.json", "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps({"summary": summary, "total": total}, indent=2))


if __name__ == "__main__":
    main()
