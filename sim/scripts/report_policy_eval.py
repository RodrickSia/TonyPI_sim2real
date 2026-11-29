#!/usr/bin/env python3
"""Evaluate a trained TonyPiFlat-v0 PPO policy and write report figures, metrics and a video.

Runs the policy under a fixed, scripted velocity-command schedule (so runs are
comparable) and a push-robustness test, then writes to --out-dir:

  velocity_tracking.png   commanded vs. measured forward speed and yaw rate
  trajectory.png          top-down pelvis path for every evaluation episode
  gait.png                left/right hip-pitch and knee angles over a few seconds
  push_robustness.png     survival rate vs. lateral push strength
  training_curves.png     episode reward and length vs. environment steps (Monitor logs)
  policy_rollout.mp4      first evaluation episode, rendered with a tracking camera
  policy_strip.png        4 frames from that video, side by side
  metrics.json            all numbers quoted in the report

Usage:
    MUJOCO_GL=egl uv run sim/scripts/report_policy_eval.py runs_local/ppo_flat_v2 \\
        --out-dir docs/midterm_report/figures
"""
import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT))  # allow `import sim.*` when run as a standalone script

import gymnasium as gym
import imageio.v2 as imageio
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

import sim.envs  # noqa: F401 registers TonyPiFlat-v0
from sim.envs.flat_env import (
    L_HIP_PITCH_ACTUATOR_IDX, L_KNEE_ACTUATOR_IDX, R_HIP_PITCH_ACTUATOR_IDX, R_KNEE_ACTUATOR_IDX,
)

# chart styling: light surface, categorical slots 1-3, muted ink for text/axes
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK_MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
plt.rcParams.update({
    "figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb",
    "axes.edgecolor": INK_MUTED, "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": INK_MUTED, "ytick.color": INK_MUTED,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False,
    "lines.linewidth": 2.0, "font.size": 10, "legend.frameon": False,
})

CONTROL_DT = 0.02  # 50 Hz, see TonyPiFlatEnv frame_skip
EPISODE_STEPS = 1000
# (start time s, vx m/s, yaw_rate rad/s) -- all inside the training command ranges
COMMAND_SCHEDULE = [(0.0, 0.20, 0.0), (5.0, 0.30, 0.0), (10.0, 0.15, 0.3), (15.0, 0.20, -0.3)]
PUSH_FORCES_N = [0.0, 2.0, 4.0, 6.0, 8.0, 10.0]
PUSH_TIME_S, PUSH_DURATION_S = 5.0, 0.1


def command_at(t: float) -> tuple[float, float]:
    vx, yaw = COMMAND_SCHEDULE[0][1:]
    for start, cvx, cyaw in COMMAND_SCHEDULE:
        if t >= start:
            vx, yaw = cvx, cyaw
    return vx, yaw


def load_policy(run_dir: Path, which: str, device: str):
    model_path = run_dir / "best_model" / "best_model.zip" if which == "best" else run_dir / "final_model.zip"
    model = PPO.load(model_path, device=device)
    vecnorm_path = run_dir / "vecnormalize.pkl"
    obs_rms = None
    if vecnorm_path.exists():
        dummy = DummyVecEnv([lambda: gym.make("TonyPiFlat-v0")])
        vn = VecNormalize.load(str(vecnorm_path), dummy)
        vn.training = False
        obs_rms = vn
    return model, obs_rms, model_path


def run_episode(env, model, obs_rms, seed: int, push_force: float = 0.0, record: bool = False):
    """One scripted episode. Returns a dict of per-step traces."""
    u = env.unwrapped
    obs, _ = env.reset(seed=seed)
    pelvis_id = mujoco.mj_name2id(u.model, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
    trace = {k: [] for k in ("t", "cmd_vx", "cmd_yaw", "vx", "yaw", "x", "y", "l_hip", "r_hip", "l_knee", "r_knee")}
    frames, total_reward, fell = [], 0.0, False
    for step in range(EPISODE_STEPS):
        t = step * CONTROL_DT
        vx_cmd, yaw_cmd = command_at(t)
        u.set_velocity_command(vx_cmd, 0.0, yaw_cmd)
        obs[-3:] = (vx_cmd, 0.0, yaw_cmd)  # the obs from the previous step still holds the old command
        u.data.xfrc_applied[pelvis_id, :] = 0.0
        if push_force > 0 and PUSH_TIME_S <= t < PUSH_TIME_S + PUSH_DURATION_S:
            u.data.xfrc_applied[pelvis_id, 1] = push_force  # lateral (world +y) push
        policy_obs = obs_rms.normalize_obs(obs[None])[0] if obs_rms is not None else obs
        action, _ = model.predict(policy_obs, deterministic=True)
        obs, reward, terminated, truncated, _ = env.step(action)
        total_reward += reward
        qpos = u.data.qpos[u._actuator_qpos_adrs]
        base_v = u._base_linear_velocity()
        for k, v in (("t", t), ("cmd_vx", vx_cmd), ("cmd_yaw", yaw_cmd), ("vx", base_v[0]),
                     ("yaw", u.data.qvel[5]), ("x", u.data.xpos[pelvis_id, 0]), ("y", u.data.xpos[pelvis_id, 1]),
                     ("l_hip", qpos[L_HIP_PITCH_ACTUATOR_IDX]), ("r_hip", qpos[R_HIP_PITCH_ACTUATOR_IDX]),
                     ("l_knee", qpos[L_KNEE_ACTUATOR_IDX]), ("r_knee", qpos[R_KNEE_ACTUATOR_IDX])):
            trace[k].append(float(v))
        if record:
            frames.append(env.render())
        if terminated:
            fell = True
            break
    u.data.xfrc_applied[:] = 0.0
    return {k: np.array(v) for k, v in trace.items()}, frames, total_reward, fell


def moving_average(x: np.ndarray, n: int) -> np.ndarray:
    """Centred rolling mean, edge-padded so the ends aren't dragged toward zero."""
    if len(x) < n:
        return x
    padded = np.pad(x, (n // 2, n - 1 - n // 2), mode="edge")
    return np.convolve(padded, np.ones(n) / n, mode="valid")


def plot_training_curves(run_dir: Path, out: Path, title: str) -> dict:
    steps_all, rew_all, len_all = [], [], []
    for f in sorted((run_dir / "monitor").glob("*.monitor.csv")):
        d = np.loadtxt(f, delimiter=",", skiprows=2, ndmin=2)
        if d.size == 0:
            continue
        steps_all.append(np.cumsum(d[:, 1]))
        rew_all.append(d[:, 0])
        len_all.append(d[:, 1])
    # each env's step count is per-env; scale to total steps across envs
    n_envs = max(len(steps_all), 1)
    steps = np.concatenate(steps_all) * n_envs
    order = np.argsort(steps)
    steps, rew, length = steps[order], np.concatenate(rew_all)[order], np.concatenate(len_all)[order]
    window = max(len(rew) // 100, 10)

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    axes[0].plot(steps / 1e6, rew, color=BLUE, alpha=0.15, linewidth=0.8)
    axes[0].plot(steps / 1e6, moving_average(rew, window), color=BLUE)
    axes[0].set(xlabel="environment steps (millions)", ylabel="episode reward", title="Episode reward")
    axes[1].plot(steps / 1e6, length, color=ORANGE, alpha=0.15, linewidth=0.8)
    axes[1].plot(steps / 1e6, moving_average(length, window), color=ORANGE)
    axes[1].set(xlabel="environment steps (millions)", ylabel="steps survived (max 1000)", title="Episode length")
    fig.suptitle(title, color=INK)
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)
    tail = slice(-max(len(rew) // 20, 1), None)
    return {"total_steps": int(steps[-1]), "final_mean_reward": float(rew[tail].mean()),
            "final_mean_length": float(length[tail].mean()), "episodes": int(len(rew))}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "docs" / "midterm_report" / "figures")
    parser.add_argument("--model", choices=["best", "final"], default="final")
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--push-episodes", type=int, default=10)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    model, obs_rms, model_path = load_policy(args.run_dir, args.model, args.device)
    env = gym.make("TonyPiFlat-v0", render_mode="rgb_array", randomize_command=False, width=640, height=480)
    total_mass = float(env.unwrapped.model.body_mass.sum())
    metrics = {"model": str(model_path), "vecnormalize_found": obs_rms is not None, "robot_mass_kg": total_mass}

    # --- scripted command-tracking episodes ---------------------------------
    traces, rewards, falls = [], [], []
    for ep in range(args.episodes):
        trace, frames, ep_reward, fell = run_episode(env, model, obs_rms, seed=ep, record=(ep == 0))
        traces.append(trace)
        rewards.append(ep_reward)
        falls.append(fell)
        if ep == 0:
            writer = imageio.get_writer(args.out_dir / "policy_rollout.mp4", fps=50, macro_block_size=8)
            for f in frames:
                writer.append_data(f)
            writer.close()
            picks = np.linspace(0, len(frames) - 1, 4).astype(int)
            imageio.imwrite(args.out_dir / "policy_strip.png", np.concatenate([frames[i] for i in picks], axis=1))
            metrics["strip_frame_times_s"] = [round(float(i * CONTROL_DT), 2) for i in picks]

    survived = [tr for tr, f in zip(traces, falls) if not f]
    settle = lambda tr: tr["t"] >= 1.0  # skip the first second (start-up transient)
    vx_err = np.concatenate([np.abs(tr["vx"] - tr["cmd_vx"])[settle(tr)] for tr in traces])
    yaw_err = np.concatenate([np.abs(tr["yaw"] - tr["cmd_yaw"])[settle(tr)] for tr in traces])
    metrics.update({
        "episodes": args.episodes,
        "survival_rate": float(np.mean([not f for f in falls])),
        "mean_episode_steps": float(np.mean([len(tr["t"]) for tr in traces])),
        "mean_episode_reward": float(np.mean(rewards)),
        "vx_mae_m_s": float(vx_err.mean()),
        "yaw_rate_mae_rad_s": float(yaw_err.mean()),
        "mean_forward_speed_m_s": float(np.mean([tr["vx"][settle(tr)].mean() for tr in traces])),
        "mean_commanded_speed_m_s": float(np.mean([tr["cmd_vx"][settle(tr)].mean() for tr in traces])),
        "mean_distance_m": float(np.mean([np.hypot(tr["x"][-1] - tr["x"][0], tr["y"][-1] - tr["y"][0]) for tr in traces])),
        "per_segment_vx_mean": {
            f"{s:.0f}-{s + 5:.0f}s (cmd vx={vx}, yaw={yaw})": float(np.mean([
                tr["vx"][(tr["t"] >= s + 1.0) & (tr["t"] < s + 5)].mean() for tr in survived
                if np.any((tr["t"] >= s + 1.0) & (tr["t"] < s + 5))])) if survived else None
            for s, vx, yaw in COMMAND_SCHEDULE
        },
    })

    # velocity tracking (episode 0) -- two panels, one measure each, no dual axis
    tr = traces[0]
    fig, axes = plt.subplots(2, 1, figsize=(9, 5), sharex=True)
    axes[0].plot(tr["t"], moving_average(tr["vx"], 25), color=BLUE, label="measured (0.5 s mean)")
    axes[0].plot(tr["t"], tr["vx"], color=BLUE, alpha=0.2, linewidth=0.8)
    axes[0].plot(tr["t"], tr["cmd_vx"], color=INK_MUTED, linestyle="--", label="command")
    axes[0].set(ylabel="forward speed (m/s)", title="Forward speed")
    axes[0].legend(loc="upper right")
    axes[1].plot(tr["t"], moving_average(tr["yaw"], 25), color=ORANGE, label="measured (0.5 s mean)")
    axes[1].plot(tr["t"], tr["yaw"], color=ORANGE, alpha=0.2, linewidth=0.8)
    axes[1].plot(tr["t"], tr["cmd_yaw"], color=INK_MUTED, linestyle="--", label="command")
    axes[1].set(xlabel="time (s)", ylabel="yaw rate (rad/s)", title="Yaw rate")
    axes[1].legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(args.out_dir / "velocity_tracking.png", dpi=200)
    plt.close(fig)

    # top-down trajectories
    fig, ax = plt.subplots(figsize=(5.5, 5))
    for i, t in enumerate(traces):
        ax.plot(t["x"] - t["x"][0], t["y"] - t["y"][0], color=BLUE, alpha=0.9 if i == 0 else 0.35,
                linewidth=2.0 if i == 0 else 1.2)
        if falls[i]:
            ax.plot(t["x"][-1] - t["x"][0], t["y"][-1] - t["y"][0], "x", color=ORANGE, markersize=8)
    ax.plot([], [], color=BLUE, label=f"pelvis path ({args.episodes} seeds)")
    if any(falls):
        ax.plot([], [], "x", color=ORANGE, label="fall")
    ax.set(xlabel="x (m)", ylabel="y (m)", title="Top-down path under the command schedule", aspect="equal")
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(args.out_dir / "trajectory.png", dpi=200)
    plt.close(fig)

    # gait: 3 s window of hip pitch and knee angles
    window = (tr["t"] >= 2.0) & (tr["t"] < 5.0)
    fig, axes = plt.subplots(2, 1, figsize=(9, 4.5), sharex=True)
    axes[0].plot(tr["t"][window], tr["l_hip"][window], color=BLUE, label="left")
    axes[0].plot(tr["t"][window], tr["r_hip"][window], color=ORANGE, label="right")
    axes[0].set(ylabel="hip pitch (rad)", title="Hip pitch")
    axes[0].legend(loc="upper right")
    axes[1].plot(tr["t"][window], tr["l_knee"][window], color=BLUE, label="left")
    axes[1].plot(tr["t"][window], tr["r_knee"][window], color=ORANGE, label="right")
    axes[1].set(xlabel="time (s)", ylabel="knee (rad)", title="Knee")
    axes[1].legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(args.out_dir / "gait.png", dpi=200)
    plt.close(fig)
    if window.any():
        metrics["hip_pitch_lr_correlation_2_5s"] = float(np.corrcoef(tr["l_hip"][window], tr["r_hip"][window])[0, 1])

    # --- push robustness ------------------------------------------------------
    push = {}
    for force in PUSH_FORCES_N:
        outcomes = [run_episode(env, model, obs_rms, seed=100 + k, push_force=force)[3] for k in range(args.push_episodes)]
        push[force] = float(np.mean([not f for f in outcomes]))
    metrics["push_survival_rate"] = {f"{k:g}N": v for k, v in push.items()}
    metrics["push_impulse_Ns"] = {f"{k:g}N": k * PUSH_DURATION_S for k in PUSH_FORCES_N}

    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    xs = np.arange(len(PUSH_FORCES_N))
    ax.bar(xs, [100 * push[f] for f in PUSH_FORCES_N], color=BLUE, width=0.6)
    for x, f in zip(xs, PUSH_FORCES_N):
        ax.text(x, 100 * push[f] + 2, f"{100 * push[f]:.0f}%", ha="center", color=INK, fontsize=9)
    ax.set_xticks(xs, [f"{f:g}" for f in PUSH_FORCES_N])
    ax.set(xlabel=f"lateral push on pelvis (N, for {PUSH_DURATION_S}s at t={PUSH_TIME_S:g}s)",
           ylabel="episodes survived (%)", ylim=(0, 110),
           title=f"Push robustness ({args.push_episodes} episodes per force)")
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    fig.savefig(args.out_dir / "push_robustness.png", dpi=200)
    plt.close(fig)

    metrics["training"] = plot_training_curves(args.run_dir, args.out_dir / "training_curves.png",
                                               f"PPO training on TonyPiFlat-v0 ({args.run_dir.name})")
    with open(args.out_dir / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    print(json.dumps(metrics, indent=2))
    env.close()


if __name__ == "__main__":
    main()
