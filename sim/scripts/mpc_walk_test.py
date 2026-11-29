#!/usr/bin/env python3
"""Run the LIPM-MPC walking controller (control/mpc) in MuJoCo and stress it.

Same protocol as sim/scripts/rigid_gait_test.py so the two are comparable:
  * nominal walk on flat ground (video + metrics)
  * lateral pushes on the pelvis (0.1 s, random time in 3-5 s), survival per force
  * uneven ground: 6 cm tiles of random height, survival per max height

The controller sees only what the robot can measure: commanded velocity, IMU
(orientation + gyro) for the stabiliser. No simulator state is fed back.

Outputs (in --out-dir): mpc_walk.mp4, mpc_strip.png, mpc_robustness.png, mpc_metrics.json

Usage:
    MUJOCO_GL=egl uv run python -I sim/scripts/mpc_walk_test.py
"""
import argparse
import json
import sys
from pathlib import Path

import imageio.v2 as imageio
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT))
from control.mpc import MpcWalker, WalkerParams  # noqa: E402

SCENE = REPO_ROOT / "sim" / "description" / "mjcf" / "scenes" / "flat_ground.xml"
HEALTHY_Z = (0.15, 0.35)      # same fall test as TonyPiFlat-v0 and the rigid-gait test
MAX_TILT = 0.75
PUSH_DURATION = 0.1

BLUE, ORANGE, INK, INK_MUTED, GRID = "#2a78d6", "#eb6834", "#0b0b0b", "#52514e", "#e4e3df"
plt.rcParams.update({
    "figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb", "axes.edgecolor": INK_MUTED,
    "axes.labelcolor": INK, "text.color": INK, "xtick.color": INK_MUTED, "ytick.color": INK_MUTED,
    "axes.grid": True, "grid.color": GRID, "axes.spines.top": False, "axes.spines.right": False,
    "font.size": 10, "legend.frameon": False,
})


class MpcSim:
    def __init__(self, params: WalkerParams, terrain_height=0.0, seed=0, width=480, height=480,
                 boxes=(), terrain_region=(-0.10, 1.20, -0.24, 0.25)):
        """boxes: obstacles with x, y, hx, hy (metres), added as 0.3 m tall walls named obs_k.
        terrain_region: (x0, x1, y0, y1) covered by random bump tiles when terrain_height > 0."""
        spec = mujoco.MjSpec.from_file(str(SCENE))
        rng = np.random.default_rng(seed)
        for k, b in enumerate(boxes):
            g = spec.worldbody.add_geom()
            g.name = f"obs_{k}"
            g.type = mujoco.mjtGeom.mjGEOM_BOX
            g.size = [b.hx, b.hy, 0.15]
            g.pos = [b.x, b.y, 0.15]
            g.rgba = [0.85, 0.3, 0.25, 1]
        if terrain_height > 0:
            x0, x1, y0, y1 = terrain_region
            for x in np.arange(x0, x1, 0.06):
                for y in np.arange(y0, y1, 0.06):
                    h = rng.uniform(0.0, terrain_height)
                    g = spec.worldbody.add_geom()
                    g.type = mujoco.mjtGeom.mjGEOM_BOX
                    g.size = [0.03, 0.03, h / 2 + 1e-4]
                    g.pos = [x, y, h / 2]
                    g.rgba = [0.55, 0.55, 0.6, 1]
        self.model = spec.compile()
        self.model.vis.global_.offwidth = max(self.model.vis.global_.offwidth, width)
        self.model.vis.global_.offheight = max(self.model.vis.global_.offheight, height)
        self.data = mujoco.MjData(self.model)
        self.params = params
        self.pelvis = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
        self.gyro_adr = self.model.sensor_adr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SENSOR, "imu_gyroscope")]
        self.width, self.height, self.renderer = width, height, None

    def reset(self, walker: MpcWalker, start_xy=(0.0, 0.0)):
        m, d = self.model, self.data
        mujoco.mj_resetDataKeyframe(m, d, 0)
        d.qpos[0:2] = start_xy
        q = walker.stand_pose()
        for a in range(m.nu):
            d.qpos[m.jnt_qposadr[m.actuator_trnid[a, 0]]] = q[a]
        d.ctrl[:] = q
        d.qpos[2] = 0.0
        mujoco.mj_forward(m, d)
        lowest = np.inf
        for g in np.where(m.geom_group == 3)[0]:
            if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX:
                corners = np.array(np.meshgrid(*[[-s, s] for s in m.geom_size[g]])).reshape(3, -1).T
                lowest = min(lowest, ((d.geom_xmat[g].reshape(3, 3) @ corners.T)[2] + d.geom_xpos[g, 2]).min())
            else:
                lowest = min(lowest, d.geom_xpos[g, 2] - m.geom_size[g, 0])
        d.qpos[2] = -lowest + 0.002
        mujoco.mj_forward(m, d)

    def imu(self):
        """What the real IMU gives (after its orientation filter): body tilt and gyro."""
        quat = self.data.qpos[3:7].copy()
        gyro = self.data.sensordata[self.gyro_adr:self.gyro_adr + 3].copy()
        return quat, gyro

    def fallen(self):
        z = self.data.xpos[self.pelvis, 2]
        up = self.data.xmat[self.pelvis].reshape(3, 3)[2, 2]
        return not (HEALTHY_Z[0] < z < HEALTHY_Z[1]) or up < np.cos(MAX_TILT)

    def run(self, vx=0.1, vy=0.0, duration=10.0, start_walk=1.0, push_force=0.0, push_time=None,
            record=False, fps=30):
        m, d = self.model, self.data
        walker = MpcWalker(m, self.params)
        self.reset(walker)
        nsub = int(round(walker.p.dt / m.opt.timestep))
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        cam.trackbodyid = self.pelvis
        cam.distance, cam.azimuth, cam.elevation = 1.0, 135.0, -15.0
        if record and self.renderer is None:
            self.renderer = mujoco.Renderer(m, height=self.height, width=self.width)
        frames, fell_at, t, next_frame = [], None, 0.0, 0.0
        x0 = d.xpos[self.pelvis, 0]
        log = {"t": [], "x": [], "y": []}
        for _ in range(int(duration / walker.p.dt)):
            on = t >= start_walk
            d.ctrl[:] = walker.step(vx if on else 0.0, vy if on else 0.0, imu=self.imu())
            for _ in range(nsub):
                d.xfrc_applied[self.pelvis, :] = 0.0
                if push_time is not None and push_time <= t < push_time + PUSH_DURATION:
                    d.xfrc_applied[self.pelvis, 1] = push_force
                mujoco.mj_step(m, d)
                t += m.opt.timestep
                if fell_at is None and self.fallen():
                    fell_at = t
                if record and t >= next_frame:
                    self.renderer.update_scene(d, camera=cam)
                    frames.append(self.renderer.render())
                    next_frame += 1.0 / fps
            log["t"].append(t)
            log["x"].append(float(d.xpos[self.pelvis, 0] - x0))
            log["y"].append(float(d.xpos[self.pelvis, 1]))
            if fell_at is not None and t > fell_at + 1.0:
                break
        walk_time = max(t - start_walk, 1e-6)
        return {"fell": fell_at is not None, "fall_time_s": fell_at, "forward_m": log["x"][-1],
                "speed_m_s": log["x"][-1] / walk_time, "duration_s": t, "frames": frames, "log": log}


def save_video(frames, path, fps=30):
    w = imageio.get_writer(path, fps=fps, macro_block_size=8)
    for f in frames:
        w.append_data(f)
    w.close()


def strip(frames, n=4):
    idx = np.linspace(0, len(frames) - 1, n).astype(int)
    return np.concatenate([frames[i] for i in idx], axis=1)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out-dir", type=Path, default=REPO_ROOT / "docs" / "midterm_report" / "figures")
    p.add_argument("--vx", type=float, default=0.1)
    p.add_argument("--duration", type=float, default=10.0)
    p.add_argument("--trials", type=int, default=10)
    p.add_argument("--speeds", type=float, nargs="+", default=[0.05, 0.1, 0.15])
    p.add_argument("--pushes", type=float, nargs="+", default=[0, 4, 8, 10, 12, 15, 20])
    p.add_argument("--terrain", type=float, nargs="+", default=[0, 0.005, 0.01, 0.015, 0.02, 0.03])
    p.add_argument("--no-stabilizer", action="store_true", help="open-loop plan, no IMU feedback")
    args = p.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    params = WalkerParams()
    if args.no_stabilizer:
        params.stabilizer = False
    metrics = {"params": {"pelvis_height": params.pelvis_height, "t_ss": params.gait.t_ss,
                          "t_ds": params.gait.t_ds, "horizon_s": params.horizon * params.dt,
                          "stabilizer": params.stabilizer}}

    # command tracking on flat ground
    metrics["tracking"] = {}
    for v in args.speeds:
        r = MpcSim(params).run(vx=v, duration=args.duration)
        metrics["tracking"][f"{v:g}"] = {"fell": r["fell"], "speed_m_s": r["speed_m_s"],
                                         "forward_m": r["forward_m"]}

    nominal = MpcSim(params).run(vx=args.vx, duration=args.duration, record=True)
    save_video(nominal["frames"], args.out_dir / "mpc_walk.mp4")
    imageio.imwrite(args.out_dir / "mpc_strip.png", strip(nominal["frames"]))
    metrics["nominal"] = {k: v for k, v in nominal.items() if k not in ("frames", "log")}

    rng = np.random.default_rng(0)
    push_res = {}
    for f in args.pushes:
        runs = [MpcSim(params).run(vx=args.vx, duration=args.duration, push_force=f,
                                   push_time=rng.uniform(3.0, 5.0)) for _ in range(args.trials)]
        push_res[f] = float(np.mean([not r["fell"] for r in runs]))
    metrics["push_survival"] = {f"{k:g}N": v for k, v in push_res.items()}

    terr_res = {}
    for h in args.terrain:
        runs = [MpcSim(params, terrain_height=h, seed=k).run(vx=args.vx, duration=args.duration)
                for k in range(args.trials)]
        terr_res[h] = float(np.mean([not r["fell"] for r in runs]))
    metrics["terrain_survival"] = {f"{k * 100:g}cm": v for k, v in terr_res.items()}

    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.4))
    for ax, levels, res, color, xl, title in (
        (axes[0], args.pushes, push_res, BLUE, f"lateral push (N, {PUSH_DURATION}s)", "Pushes"),
        (axes[1], args.terrain, terr_res, ORANGE, "max ground bump height (cm)", "Uneven ground"),
    ):
        xs = np.arange(len(levels))
        vals = [res[v] for v in levels]
        ax.bar(xs, [100 * v for v in vals], color=color, width=0.6)
        labels = [f"{v:g}" for v in levels] if ax is axes[0] else [f"{v * 100:g}" for v in levels]
        ax.set_xticks(xs, labels)
        ax.set(xlabel=xl, ylabel="runs without a fall (%)", ylim=(0, 110), title=title)
        ax.grid(axis="x", visible=False)
        for x, v in enumerate(vals):
            ax.text(x, 100 * v + 2, f"{100 * v:.0f}%", ha="center", fontsize=9)
    fig.suptitle(f"LIPM-MPC walking at {args.vx:g} m/s ({args.trials} runs per level)")
    fig.tight_layout()
    fig.savefig(args.out_dir / "mpc_robustness.png", dpi=200)

    with open(args.out_dir / "mpc_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
