#!/usr/bin/env python3
"""Replay the stock Hiwonder walking clips (.d6a) open-loop in MuJoCo and stress them.

The stock TonyPi walks by playing pre-recorded servo frames ("action groups") with
no feedback. This script plays the same frames on our model, then adds disturbances
-- lateral pushes on the pelvis and uneven ground -- to show where open-loop
playback breaks.

Servo -> joint calibration (zero pulse, direction) follows pab47/TonyPi
control/servo_map.py, which was checked against the real robot. Sign flips between
that model's joint axes and ours were found kinematically (feet flat in the crouch);
the roll-pair direction is --roll-sign.

Outputs (in --out-dir): rigid_walk.mp4, rigid_push_fail.mp4, rigid_terrain_fail.mp4,
rigid_strip.png, rigid_fail_strip.png, rigid_robustness.png, rigid_metrics.json

Usage:
    MUJOCO_GL=egl uv run python -I sim/scripts/rigid_gait_test.py --clip-dir <dir with .d6a files>
"""
import argparse
import json
import sqlite3
import sys
from pathlib import Path

import imageio.v2 as imageio
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
SCENE = REPO_ROOT / "sim" / "description" / "mjcf" / "scenes" / "flat_ground.xml"

PULSE_PER_RAD = 1000.0 / np.radians(240.0)
# pab47/TonyPi control/servo_map.py: pulse at the sim zero pose, and direction
ZERO = {1: 498, 2: 479, 3: 247, 4: 413, 5: 508, 6: 500, 7: 870, 8: 664,
        9: 495, 10: 515, 11: 762, 12: 584, 13: 500, 14: 516, 15: 129, 16: 337}
SIGN = {1: +1, 2: +1, 3: +1, 4: -1, 5: -1, 6: -1, 7: -1, 8: +1,
        9: +1, 10: -1, 11: -1, 12: +1, 13: -1, 14: -1, 15: -1, 16: -1}
# servo offset within a side (left = 1..8, right = 9..16) -> our joint suffix
SIDE_LAYOUT = ["ankle_roll", "ankle_pitch", "knee", "hip_pitch", "hip_roll",
               "elbow", "upperarm_roll", "shoulder_pitch"]

HEALTHY_Z = (0.15, 0.35)        # same fall test as TonyPiFlat-v0
MAX_TILT = 0.75
PUSH_DURATION = 0.1

# chart styling (light surface, categorical slots 1-2)
BLUE, ORANGE, INK, INK_MUTED, GRID = "#2a78d6", "#eb6834", "#0b0b0b", "#52514e", "#e4e3df"
plt.rcParams.update({
    "figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb", "axes.edgecolor": INK_MUTED,
    "axes.labelcolor": INK, "text.color": INK, "xtick.color": INK_MUTED, "ytick.color": INK_MUTED,
    "axes.grid": True, "grid.color": GRID, "axes.spines.top": False, "axes.spines.right": False,
    "font.size": 10, "legend.frameon": False,
})


def load_clip(path: Path):
    """[(time_s, {servo_id: pulse})] from a .d6a SQLite file (read-only)."""
    con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    cols = [r[1] for r in con.execute("PRAGMA table_info(ActionGroup)")]
    servo_cols = [c for c in cols if c.startswith("Servo")]
    rows = con.execute(f"SELECT Time, {', '.join(servo_cols)} FROM ActionGroup ORDER BY [Index]").fetchall()
    con.close()
    ids = [int(c[len("Servo"):]) for c in servo_cols]
    return [(row[0] / 1000.0, dict(zip(ids, row[1:]))) for row in rows]


class RigidWalker:
    def __init__(self, roll_sign: int, terrain_height: float = 0.0, seed: int = 0, width=480, height=480):
        spec = mujoco.MjSpec.from_file(str(SCENE))
        rng = np.random.default_rng(seed)
        if terrain_height > 0:
            # "rough road": random 6x6 cm tiles of height 0..terrain_height ahead of the robot
            for x in np.arange(-0.10, 1.20, 0.06):
                for y in np.arange(-0.24, 0.25, 0.06):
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
        m = self.model
        self.pelvis = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
        flips = {"knee": 1, "hip_pitch": 1, "ankle_pitch": 1, "hip_roll": roll_sign, "ankle_roll": roll_sign,
                 "elbow": 1, "upperarm_roll": 1, "shoulder_pitch": 1}
        # servo id -> (actuator index, sign flip)
        self.servo_act = {}
        for side, base in (("l", 1), ("r", 9)):
            for off, joint in enumerate(SIDE_LAYOUT):
                act = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, f"{side}_{joint}")
                self.servo_act[base + off] = (act, flips[joint])
        self.width, self.height = width, height
        self.renderer = None

    def targets(self, servos: dict, prev: np.ndarray) -> np.ndarray:
        q = prev.copy()
        for sid, pulse in servos.items():
            if sid in self.servo_act:
                act, flip = self.servo_act[sid]
                lo, hi = self.model.actuator_ctrlrange[act]
                q[act] = np.clip(flip * SIGN[sid] * (pulse - ZERO[sid]) / PULSE_PER_RAD, lo, hi)
        return q

    def reset_to(self, stand_servos: dict):
        m, d = self.model, self.data
        mujoco.mj_resetDataKeyframe(m, d, 0)
        q = self.targets(stand_servos, np.zeros(m.nu))
        for a in range(m.nu):
            d.qpos[m.jnt_qposadr[m.actuator_trnid[a, 0]]] = q[a]
        d.ctrl[:] = q
        # lower the base until the lowest robot collision geom touches the floor
        d.qpos[2] = 0.0
        mujoco.mj_forward(m, d)
        lowest = np.inf
        for g in np.where(m.geom_group == 3)[0]:
            if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX:
                corners = np.array(np.meshgrid(*[[-s, s] for s in m.geom_size[g]])).reshape(3, -1).T
                z = (d.geom_xmat[g].reshape(3, 3) @ corners.T)[2] + d.geom_xpos[g, 2]
                lowest = min(lowest, z.min())
            else:
                lowest = min(lowest, d.geom_xpos[g, 2] - m.geom_size[g, 0])
        d.qpos[2] = -lowest + 0.002
        mujoco.mj_forward(m, d)
        return q

    def fallen(self) -> bool:
        z = self.data.xpos[self.pelvis, 2]
        up = self.data.xmat[self.pelvis].reshape(3, 3)[2, 2]
        return not (HEALTHY_Z[0] < z < HEALTHY_Z[1]) or up < np.cos(MAX_TILT)

    def run(self, sequence, push_force=0.0, push_time=None, record=False, fps=30):
        """Play [(time_s, servos)] frames. Returns dict with fall info, distance, frames."""
        m, d = self.model, self.data
        q_prev = self.reset_to(sequence[0][1])
        frames, t, fell_at = [], 0.0, None
        next_frame_t = 0.0
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        cam.trackbodyid = self.pelvis
        cam.distance, cam.azimuth, cam.elevation = 1.0, 135.0, -15.0
        if record and self.renderer is None:
            self.renderer = mujoco.Renderer(m, height=self.height, width=self.width)
        x0 = d.xpos[self.pelvis, 0]
        for dur, servos in sequence:
            q_new = self.targets(servos, q_prev)
            n = max(int(round(dur / m.opt.timestep)), 1)
            for i in range(n):
                d.ctrl[:] = q_prev + (q_new - q_prev) * min(1.0, (i + 1) / n)
                d.xfrc_applied[self.pelvis, :] = 0.0
                if push_time is not None and push_time <= t < push_time + PUSH_DURATION:
                    d.xfrc_applied[self.pelvis, 1] = push_force
                mujoco.mj_step(m, d)
                t += m.opt.timestep
                if fell_at is None and self.fallen():
                    fell_at = t
                if record and t >= next_frame_t:
                    self.renderer.update_scene(d, camera=cam)
                    frames.append(self.renderer.render())
                    next_frame_t += 1.0 / fps
            q_prev = q_new
            if fell_at is not None and t > fell_at + 1.0:
                break
        return {"fell": fell_at is not None, "fall_time_s": fell_at,
                "forward_m": float(d.xpos[self.pelvis, 0] - x0), "duration_s": t, "frames": frames}


def build_sequence(clip_dir: Path, cycles: int):
    stand = load_clip(clip_dir / "stand.d6a")
    seq = [(1.0, stand[0][1])]
    seq += load_clip(clip_dir / "go_forward_start.d6a")
    for _ in range(cycles):
        seq += load_clip(clip_dir / "go_forward.d6a")
    seq += load_clip(clip_dir / "go_forward_end.d6a")
    seq += [(1.0, stand[0][1])]
    return seq


def save_video(frames, path, fps=30):
    w = imageio.get_writer(path, fps=fps, macro_block_size=8)
    for f in frames:
        w.append_data(f)
    w.close()


def strip(frames, n=4, upto=None):
    upto = len(frames) if upto is None else min(upto, len(frames))
    idx = np.linspace(0, upto - 1, n).astype(int)
    return np.concatenate([frames[i] for i in idx], axis=1)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--clip-dir", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, default=REPO_ROOT / "docs" / "midterm_report" / "figures")
    p.add_argument("--roll-sign", type=int, choices=[1, -1], default=None,
                   help="direction of the hip/ankle roll pair; default: pick the one that walks")
    p.add_argument("--cycles", type=int, default=8)
    p.add_argument("--trials", type=int, default=10)
    p.add_argument("--pushes", type=float, nargs="+", default=[0, 4, 8, 10, 12, 15, 20])
    p.add_argument("--terrain", type=float, nargs="+", default=[0, 0.005, 0.01, 0.015, 0.02, 0.03])
    args = p.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    seq = build_sequence(args.clip_dir, args.cycles)
    clip_period = sum(t for t, _ in load_clip(args.clip_dir / "go_forward.d6a"))
    metrics = {"cycles": args.cycles, "go_forward_period_s": clip_period,
               "sequence_duration_s": sum(t for t, _ in seq)}

    # pick the roll direction that walks on flat ground
    if args.roll_sign is None:
        trial = {s: RigidWalker(s).run(seq) for s in (1, -1)}
        metrics["roll_sign_test"] = {str(s): {k: v for k, v in r.items() if k != "frames"} for s, r in trial.items()}
        ok = [s for s in (1, -1) if not trial[s]["fell"]]
        args.roll_sign = max(ok or (1, -1), key=lambda s: trial[s]["forward_m"])
    metrics["roll_sign"] = args.roll_sign

    # nominal walk video
    nominal = RigidWalker(args.roll_sign).run(seq, record=True)
    save_video(nominal["frames"], args.out_dir / "rigid_walk.mp4")
    imageio.imwrite(args.out_dir / "rigid_strip.png", strip(nominal["frames"]))
    metrics["nominal"] = {k: v for k, v in nominal.items() if k != "frames"}
    metrics["nominal"]["speed_m_s"] = nominal["forward_m"] / nominal["duration_s"]

    # push sweep: lateral push at a random time inside the steady walking phase
    rng = np.random.default_rng(0)
    push_res = {}
    for f in args.pushes:
        runs = [RigidWalker(args.roll_sign).run(seq, push_force=f, push_time=rng.uniform(3.0, 5.0))
                for _ in range(args.trials)]
        push_res[f] = float(np.mean([not r["fell"] for r in runs]))
    metrics["push_survival"] = {f"{k:g}N": v for k, v in push_res.items()}

    # terrain sweep: random tile heights, a new layout per trial
    terr_res, terr_dist = {}, {}
    for h in args.terrain:
        runs = [RigidWalker(args.roll_sign, terrain_height=h, seed=k).run(seq) for k in range(args.trials)]
        terr_res[h] = float(np.mean([not r["fell"] for r in runs]))
        terr_dist[h] = float(np.mean([r["forward_m"] for r in runs]))
    metrics["terrain_survival"] = {f"{k * 100:g}cm": v for k, v in terr_res.items()}
    metrics["terrain_forward_m"] = {f"{k * 100:g}cm": v for k, v in terr_dist.items()}

    # failure videos: weakest disturbance that makes it fall in a seeded run
    for kind, levels, make in (
        ("push", args.pushes, lambda lv, s: RigidWalker(args.roll_sign).run(seq, push_force=lv, push_time=3.0 + 0.2 * s, record=True)),
        ("terrain", args.terrain, lambda lv, s: RigidWalker(args.roll_sign, terrain_height=lv, seed=s).run(seq, record=True)),
    ):
        for lv in levels:
            if lv == 0:
                continue
            found = None
            for s in range(args.trials):
                r = make(lv, s)
                if r["fell"]:
                    found = r
                    break
            if found:
                save_video(found["frames"], args.out_dir / f"rigid_{kind}_fail.mp4")
                fall_frame = int(found["fall_time_s"] * 30)
                imageio.imwrite(args.out_dir / f"rigid_{kind}_fail_strip.png",
                                strip(found["frames"], upto=fall_frame + 20))
                metrics[f"{kind}_fail_video"] = {"level": lv, "fall_time_s": found["fall_time_s"]}
                break

    # robustness chart: two panels, one measure each
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.4))
    xs = np.arange(len(args.pushes))
    axes[0].bar(xs, [100 * push_res[f] for f in args.pushes], color=BLUE, width=0.6)
    axes[0].set_xticks(xs, [f"{f:g}" for f in args.pushes])
    axes[0].set(xlabel=f"lateral push (N, {PUSH_DURATION}s)", ylabel="runs without a fall (%)",
                ylim=(0, 110), title="Pushes")
    xs = np.arange(len(args.terrain))
    axes[1].bar(xs, [100 * terr_res[h] for h in args.terrain], color=ORANGE, width=0.6)
    axes[1].set_xticks(xs, [f"{h * 100:g}" for h in args.terrain])
    axes[1].set(xlabel="max ground bump height (cm)", ylabel="runs without a fall (%)",
                ylim=(0, 110), title="Uneven ground")
    for ax, vals in ((axes[0], [push_res[f] for f in args.pushes]), (axes[1], [terr_res[h] for h in args.terrain])):
        ax.grid(axis="x", visible=False)
        for x, v in enumerate(vals):
            ax.text(x, 100 * v + 2, f"{100 * v:.0f}%", ha="center", fontsize=9)
    fig.suptitle(f"Stock rigid gait, open loop ({args.trials} runs per level)")
    fig.tight_layout()
    fig.savefig(args.out_dir / "rigid_robustness.png", dpi=200)

    with open(args.out_dir / "rigid_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
