"""Deterministic evaluation script for trained MAPPO-dMPC checkpoints."""

import csv
import os
import time
from pathlib import Path

import hydra
import numpy as np
import torch
from omegaconf import OmegaConf
from torchrl.envs.transforms import Compose, InitTracker, TransformedEnv
from torchrl.envs.utils import ExplorationType, set_exploration_type

from omni_drones import init_simulation_app
from omni_drones.learning import ALGOS

torch.backends.cuda.enable_flash_sdp(False)
torch.backends.cuda.enable_mem_efficient_sdp(False)
torch.backends.cuda.enable_math_sdp(True)


def normalized_laplacian(positions: torch.Tensor) -> torch.Tensor:
    """Compute symmetric normalized Laplacian with Euclidean edge weights."""
    # positions: [T, N, 3]
    dist = torch.cdist(positions, positions, p=2)
    deg = dist.sum(dim=-1).clamp_min(1e-8)
    inv_sqrt_deg = deg.rsqrt()
    eye = torch.eye(positions.shape[-2], device=positions.device, dtype=positions.dtype)
    return eye - inv_sqrt_deg.unsqueeze(-1) * dist * inv_sqrt_deg.unsqueeze(-2)


def formation_rmse_kabsch(positions: torch.Tensor, ref_formation: torch.Tensor) -> torch.Tensor:
    """Compute rigid-alignment (SO(3) + translation) formation RMSE per step."""
    # positions: [T, N, 3], ref_formation: [N, 3]
    p_centered = positions - positions.mean(dim=1, keepdim=True)
    ref_centered = ref_formation - ref_formation.mean(dim=0, keepdim=True)
    cov = torch.matmul(p_centered.transpose(-1, -2), ref_centered.unsqueeze(0))
    u, _, vh = torch.linalg.svd(cov)
    v = vh.transpose(-1, -2)
    rot = torch.matmul(v, u.transpose(-1, -2))
    det = torch.linalg.det(rot)
    sign = torch.ones_like(det)
    sign = torch.where(det < 0, -sign, sign)
    diag = torch.ones(positions.shape[0], 3, device=positions.device, dtype=positions.dtype)
    diag[:, 2] = sign
    rot = torch.matmul(v * diag.unsqueeze(1), u.transpose(-1, -2))
    aligned = torch.matmul(p_centered, rot.transpose(-1, -2))
    residual = aligned - ref_centered.unsqueeze(0)
    return residual.pow(2).sum(dim=-1).mean(dim=-1).sqrt()


def compute_episode_metrics(data: dict, ref_formation: torch.Tensor, ref_lap: torch.Tensor,
                            dt: float, half_width: float, half_height: float,
                            initial_pos: torch.Tensor, initial_gate_pos: torch.Tensor,
                            initial_theta: float, latency_ms: torch.Tensor) -> dict:
    """Compute traversal success, formation quality, smoothness, and timing metrics."""
    pos = data["drone_pos"][:, 0]          # [T, N, 3]
    vel = data["drone_vel"][:, 0]          # [T, N, 3]
    ang_vel = data["drone_ang_vel"][:, 0]  # [T, N, 3]
    gate = data["gate_pos"][:, 0]          # [T, 1, 3] (first/active gate)
    gate_rot = data["gate_rot"][:, 0]      # [T, 1, 4]

    # World-aligned box traversal check (Table II criterion)
    x_rel = pos[..., 0] - gate[..., 0]
    first_cross_world = (x_rel > 0) & ((x_rel > 0).int().cumsum(dim=0) == 1)
    inside_world = (
        ((pos[..., 1] - gate[..., 1]).abs() < half_width)
        & ((pos[..., 2] - gate[..., 2]).abs() < half_height)
    )
    world_pass = (first_cross_world & inside_world).any(dim=0)

    # Interpolated rotated-gate-frame check (Table VI Rotated criterion)
    prev_pos = torch.cat((initial_pos.unsqueeze(0), pos[:-1]), dim=0)
    prev_gate = torch.cat((initial_gate_pos.unsqueeze(0), gate[:-1]), dim=0)
    theta = 2.0 * torch.atan2(gate_rot[..., 0], gate_rot[..., 3])
    prev_theta = torch.cat((theta.new_full((1, 1), initial_theta), theta[:-1]), dim=0)
    prev_x = prev_pos[..., 0] - prev_gate[..., 0]
    crossing = (prev_x <= 0) & (x_rel > 0)
    frac = (-prev_x / (x_rel - prev_x).clamp_min(1e-8)).clamp(0.0, 1.0)
    rel_interp = torch.lerp(prev_pos - prev_gate, pos - gate, frac.unsqueeze(-1))
    theta_interp = torch.lerp(prev_theta, theta, frac)
    local_y = rel_interp[..., 1] * theta_interp.cos() + rel_interp[..., 2] * theta_interp.sin()
    local_z = -rel_interp[..., 1] * theta_interp.sin() + rel_interp[..., 2] * theta_interp.cos()
    first_cross_rot = crossing & (crossing.int().cumsum(dim=0) == 1)
    inside_rot = (local_y.abs() < half_width) & (local_z.abs() < half_height)
    rot_pass = (first_cross_rot & inside_rot).any(dim=0)

    # Pairwise inter-agent separation
    pdist = torch.cdist(pos, pos, p=2)
    n_agents = pos.shape[1]
    eye_mask = torch.eye(n_agents, dtype=torch.bool, device=pos.device).unsqueeze(0)
    min_sep = pdist.masked_fill(eye_mask, float("inf")).min().item()

    # Formation quality
    lap_t = normalized_laplacian(pos)
    lap_cost = torch.linalg.norm(lap_t - ref_lap.unsqueeze(0), ord="fro", dim=(-2, -1)).mean().item()
    rmse = formation_rmse_kabsch(pos, ref_formation).mean().item()

    # Kinematics and smoothness
    avg_speed = vel.norm(dim=-1).mean().item()
    avg_ang_vel = ang_vel.norm(dim=-1).mean().item()
    jerk = (
        vel.diff(n=2, dim=0).norm(dim=-1).mean().item() / (dt ** 2)
        if pos.shape[0] > 2 else float("nan")
    )
    path_len = pos.diff(dim=0).norm(dim=-1).sum(dim=0).mean().item()

    return {
        "steps": int(pos.shape[0]),
        "success_table_ii": int(world_pass.all().item()),
        "success_rotated": int(rot_pass.all().item()),
        "sep_violation": int(min_sep < 0.18),
        "min_separation_m": float(min_sep),
        "speed_m_s": float(avg_speed),
        "angular_vel_rad_s": float(avg_ang_vel),
        "jerk_m_s3": float(jerk),
        "path_length_m": float(path_len),
        "laplacian_cost": float(lap_cost),
        "formation_rmse_m": float(rmse),
        "inference_mean_ms": float(latency_ms.mean().item()),
    }


@hydra.main(version_base=None, config_path=".", config_name="train")
def main(cfg):
    OmegaConf.register_new_resolver("eval", eval)
    OmegaConf.resolve(cfg)
    OmegaConf.set_struct(cfg, False)

    checkpoint_path = cfg.get("checkpoint_path", None)
    if not checkpoint_path or not os.path.isfile(checkpoint_path):
        raise FileNotFoundError(
            "Please provide a valid checkpoint via `checkpoint_path=/path/to/checkpoint.pt`."
        )

    # Configure deterministic single-environment evaluation
    cfg.headless = cfg.get("headless", True)
    cfg.task.eval = True
    cfg.task.env.num_envs = 1
    cfg.env.num_envs = 1
    cfg.task.ravel_obs = False
    cfg.task.ravel_obs_central = False

    eval_angles = list(cfg.get("eval_angles", [-1, 90, 60, 45, 30, 15]))
    episodes_per_angle = int(cfg.get("eval_episodes", 10))
    base_seed = int(cfg.get("seed", 0))
    output_csv = cfg.get("eval_output_csv", None)

    simulation_app = init_simulation_app(cfg)
    try:
        from omni_drones.envs.isaac_env import IsaacEnv

        env_class = IsaacEnv.REGISTRY[cfg.task.name]
        base_env = env_class(cfg, headless=cfg.headless)
        cfg.algo.num_envs = base_env.num_envs
        cfg.algo.mpc_dt = base_env.mpc_dt
        cfg.algo.mpc_horizon = base_env.mpc_horizon

        env = TransformedEnv(base_env, Compose(InitTracker())).eval()
        policy = ALGOS[cfg.algo.name.lower()](
            cfg.algo,
            env.observation_spec,
            env.action_spec,
            env.reward_spec,
            device=base_env.device,
        )
        state_dict = torch.load(checkpoint_path, map_location=base_env.device)
        policy.load_state_dict(state_dict)
        policy.eval()

        ref_formation = base_env.formation.detach().cpu().float()
        ref_lap = normalized_laplacian(ref_formation.unsqueeze(0))[0]
        half_w = float(base_env.gate_width) / 2.0
        half_h = float(base_env.gate_height) / 2.0
        dt = float(base_env.dt)
        device = torch.device(base_env.device)

        rows = []
        ep_idx = 0
        with torch.no_grad(), set_exploration_type(ExplorationType.MODE):
            for angle in eval_angles:
                for k in range(episodes_per_angle):
                    ep_seed = base_seed + ep_idx
                    ep_idx += 1
                    torch.manual_seed(ep_seed)
                    np.random.seed(ep_seed)
                    env.set_seed(ep_seed)
                    base_env.gate_init_thetas = angle

                    td = env.reset()
                    base_env.pop_eval_data()
                    init_pos = base_env.drone.pos[0].detach().cpu().float()
                    init_gate_pos = base_env.gate_positions[0, :1].detach().cpu().float()
                    init_theta = float(base_env.gate_pendulum_state[0, 0, 0].item())

                    timings = []
                    for _ in range(base_env.max_episode_length):
                        if device.type == "cuda":
                            torch.cuda.synchronize(device)
                        t0 = time.perf_counter()
                        td = policy(td)
                        if device.type == "cuda":
                            torch.cuda.synchronize(device)
                        timings.append((time.perf_counter() - t0) * 1000.0)
                        td = env.step(td)["next"]
                        if td["done"].any():
                            break

                    data = base_env.pop_eval_data()
                    metrics = compute_episode_metrics(
                        data, ref_formation, ref_lap, dt, half_w, half_h,
                        init_pos, init_gate_pos, init_theta, torch.tensor(timings),
                    )
                    metrics["angle"] = angle
                    metrics["seed"] = ep_seed
                    rows.append(metrics)
                    print(
                        f"[{ep_idx:02d}/{len(eval_angles)*episodes_per_angle}] "
                        f"angle={angle:>3} seed={ep_seed} "
                        f"pass(T2/Rot)={metrics['success_table_ii']}/{metrics['success_rotated']} "
                        f"sep={metrics['min_separation_m']:.3f}m "
                        f"rmse={metrics['formation_rmse_m']:.3f}m "
                        f"jerk={metrics['jerk_m_s3']:.1f}m/s^3 "
                        f"lat={metrics['inference_mean_ms']:.2f}ms",
                        flush=True,
                    )

        n = len(rows)
        print("\n" + "=" * 72)
        print(f"Summary across {n} deterministic episodes ({checkpoint_path}):")
        print(f"  Passage (Table II): {sum(r['success_table_ii'] for r in rows)}/{n}")
        print(f"  Passage (Rotated) : {sum(r['success_rotated'] for r in rows)}/{n}")
        print(f"  Sep. < 0.18 m     : {sum(r['sep_violation'] for r in rows)}/{n}")
        for key, label in [
            ("speed_m_s", "Avg Velocity (m/s)"),
            ("angular_vel_rad_s", "Avg Ang. Velocity (rad/s)"),
            ("jerk_m_s3", "Smoothness Jerk (m/s^3)"),
            ("path_length_m", "Avg Path Length (m)"),
            ("laplacian_cost", "Laplacian Cost"),
            ("formation_rmse_m", "Formation RMSE (m)"),
            ("inference_mean_ms", "Inference Time (ms)"),
        ]:
            vals = np.array([r[key] for r in rows], dtype=np.float64)
            print(f"  {label:<26}: {vals.mean():.4f} +/- {vals.std(ddof=1 if n > 1 else 0):.4f}")
        print("=" * 72)

        if output_csv:
            out_path = Path(output_csv)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            with out_path.open("w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                writer.writeheader()
                writer.writerows(rows)
            print(f"Saved per-episode metrics to {out_path}")
    finally:
        simulation_app.close()


if __name__ == "__main__":
    main()
