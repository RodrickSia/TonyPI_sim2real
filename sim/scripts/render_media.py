#!/usr/bin/env python3
"""Render report figures and a joint-sweep video of the TonyPi MuJoCo model, offscreen.

Produces, in --out-dir:
  sim_front.png, sim_side.png, sim_back.png, sim_iso.png  -- robot in the "home" pose
  sim_collision.png                                        -- collision geoms only
  joint_sweep.mp4                                          -- each joint group swept in turn
  joint_sweep_strip.png                                    -- 4 frames from the video, side by side

The robot base is held fixed in the air (gravity off) for the sweep so every
joint's range is visible without the robot falling over.

Usage:
    MUJOCO_GL=egl uv run sim/scripts/render_media.py --out-dir docs/midterm_report/figures
"""
import argparse
from pathlib import Path

import imageio.v2 as imageio
import mujoco
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
SCENE = REPO_ROOT / "sim" / "description" / "mjcf" / "scenes" / "flat_ground.xml"

# (label, actuator names, amplitude as a fraction of the joint's half-range)
SWEEP_GROUPS = [
    ("Head: neck yaw + head pitch", ["neck_yaw", "head_pitch"], 0.6),
    ("Arms: shoulder pitch", ["l_shoulder_pitch", "r_shoulder_pitch"], 0.8),
    ("Arms: upper-arm roll", ["l_upperarm_roll", "r_upperarm_roll"], 0.8),
    ("Arms: elbow", ["l_elbow", "r_elbow"], 0.6),
    ("Legs: hip roll", ["l_hip_roll", "r_hip_roll"], 0.4),
    ("Legs: hip pitch", ["l_hip_pitch", "r_hip_pitch"], 0.35),
    ("Legs: knee", ["l_knee", "r_knee"], 0.5),
    ("Legs: ankle pitch + roll", ["l_ankle_pitch", "r_ankle_pitch", "l_ankle_roll", "r_ankle_roll"], 0.3),
]


def make_camera(azimuth: float, elevation: float, distance: float, lookat_z: float) -> mujoco.MjvCamera:
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.azimuth, cam.elevation, cam.distance = azimuth, elevation, distance
    cam.lookat[:] = [0.0, 0.0, lookat_z]
    return cam


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "docs" / "midterm_report" / "figures")
    parser.add_argument("--width", type=int, default=960)
    parser.add_argument("--height", type=int, default=960)
    parser.add_argument("--seconds-per-group", type=float, default=2.5)
    parser.add_argument("--fps", type=int, default=30)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    model = mujoco.MjModel.from_xml_path(str(SCENE))
    # the scene's default offscreen framebuffer is 640x480; enlarge it for report-quality renders
    model.vis.global_.offwidth = max(model.vis.global_.offwidth, args.width)
    model.vis.global_.offheight = max(model.vis.global_.offheight, args.height)
    data = mujoco.MjData(model)
    home_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, "home")
    mujoco.mj_resetDataKeyframe(model, data, home_id)
    mujoco.mj_forward(model, data)
    home_qpos = data.qpos.copy()
    pelvis_z = data.xpos[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "pelvis"), 2]

    renderer = mujoco.Renderer(model, height=args.height, width=args.width)

    # --- still images of the home pose --------------------------------------
    views = {
        "sim_front": make_camera(180.0, -10.0, 0.8, pelvis_z * 0.8),
        "sim_side": make_camera(90.0, -10.0, 0.8, pelvis_z * 0.8),
        "sim_back": make_camera(0.0, -10.0, 0.8, pelvis_z * 0.8),
        "sim_iso": make_camera(135.0, -20.0, 0.85, pelvis_z * 0.8),
    }
    for name, cam in views.items():
        renderer.update_scene(data, camera=cam)
        imageio.imwrite(args.out_dir / f"{name}.png", renderer.render())

    # collision geoms only: they live in geom group 3 with alpha 0 (see tonypi.xml's
    # "collision" default class), so tint them visible for this one render, then restore
    opt = mujoco.MjvOption()
    for g in range(6):
        opt.geomgroup[g] = 0
    opt.geomgroup[0] = 1  # floor
    opt.geomgroup[3] = 1  # robot collision primitives
    collision_ids = np.where(model.geom_group == 3)[0]
    saved_rgba = model.geom_rgba[collision_ids].copy()
    model.geom_rgba[collision_ids] = [0.9, 0.45, 0.1, 0.85]
    renderer.update_scene(data, camera=views["sim_iso"], scene_option=opt)
    imageio.imwrite(args.out_dir / "sim_collision.png", renderer.render())
    model.geom_rgba[collision_ids] = saved_rgba

    # --- joint sweep video (kinematic: set qpos directly, no dynamics) -------
    frames_per_group = int(args.seconds_per_group * args.fps)
    cam = make_camera(150.0, -15.0, 0.75, pelvis_z * 0.8)
    writer = imageio.get_writer(args.out_dir / "joint_sweep.mp4", fps=args.fps, macro_block_size=8)
    strip_frames = []
    for label, actuators, amp in SWEEP_GROUPS:
        joint_ids = [model.actuator_trnid[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, a), 0] for a in actuators]
        for i in range(frames_per_group):
            phase = 2 * np.pi * i / frames_per_group
            data.qpos[:] = home_qpos
            for k, j in enumerate(joint_ids):
                lo, hi = model.jnt_range[j]
                adr = model.jnt_qposadr[j]
                centre = home_qpos[adr]
                half = amp * (hi - lo) / 2
                # left/right pairs move mirrored for roll/yaw-like joints, in phase otherwise
                sign = -1.0 if (k % 2 == 1 and ("roll" in actuators[k] or "yaw" in actuators[k])) else 1.0
                data.qpos[adr] = np.clip(centre + sign * half * np.sin(phase), lo, hi)
            mujoco.mj_forward(model, data)
            renderer.update_scene(data, camera=cam)
            frame = renderer.render()
            writer.append_data(frame)
            if i == frames_per_group // 4 and label.startswith(("Head", "Arms: shoulder", "Legs: hip pitch", "Legs: knee")):
                strip_frames.append(frame)
    writer.close()
    imageio.imwrite(args.out_dir / "joint_sweep_strip.png", np.concatenate(strip_frames, axis=1))

    print(f"wrote media to {args.out_dir}")


if __name__ == "__main__":
    main()
