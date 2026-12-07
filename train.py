import logging
import os
import time
import threading

import hydra
import torch
import numpy as np
import pandas as pd
import wandb
import matplotlib.pyplot as plt

from torch.func import vmap
from tqdm import tqdm
from omegaconf import OmegaConf

from omni_drones import init_simulation_app
from torchrl.data import CompositeSpec
from torchrl.envs.utils import set_exploration_type, ExplorationType
from omni_drones.utils.torchrl import SyncDataCollector
from omni_drones.utils.torchrl.transforms import (
    FromMultiDiscreteAction,
    FromDiscreteAction,
    ravel_composite,
    AttitudeController,
    RateController,
)
from omni_drones.utils.wandb import init_wandb
from omni_drones.utils.torchrl import RenderCallback, EpisodeStats
from omni_drones.learning import ALGOS

from setproctitle import setproctitle
from torchrl.envs.transforms import TransformedEnv, InitTracker, Compose

torch.backends.cuda.enable_flash_sdp(False)
torch.backends.cuda.enable_mem_efficient_sdp(False)
torch.backends.cuda.enable_math_sdp(True)


@hydra.main(version_base=None, config_path=".", config_name="train")
def main(cfg):
    OmegaConf.register_new_resolver("eval", eval)
    OmegaConf.resolve(cfg)
    OmegaConf.set_struct(cfg, False)

    print("-------------------------------")
    print("Cfgs:",OmegaConf.to_yaml(cfg, resolve=True))
    print("-------------------------------")

    run = init_wandb(cfg)
    simulation_app = init_simulation_app(cfg)

    from omni_drones.envs.isaac_env import IsaacEnv
    print("Available environments:", IsaacEnv.REGISTRY.keys())
    env_class = IsaacEnv.REGISTRY[cfg.task.name]
    algo_name = cfg.algo.name.lower()
    if algo_name in {"mappo_graph", "mappo_graph_attention", "mpc_mappo"}:
        if cfg.task.get("ravel_obs", False) or cfg.task.get("ravel_obs_central", False):
            print("[INFO] Disabling observation raveling for graph-attention policy.")
        cfg.task.ravel_obs = False
        cfg.task.ravel_obs_central = False
    base_env = env_class(cfg, headless=cfg.headless)
    # propagate env.num_envs into algo.num_envs so algorithms know how many envs to expect
    cfg.algo.num_envs = getattr(base_env, "num_envs", 1)
    cfg.algo.mpc_dt = base_env.mpc_dt
    cfg.algo.mpc_horizon = base_env.mpc_horizon
    run.config.update({
        "algo.num_envs": cfg.algo.num_envs,
        "algo.mpc_dt": cfg.algo.mpc_dt,
        "algo.mpc_horizon": cfg.algo.mpc_horizon,
    }, allow_val_change=True)
    run.summary["training_phase"] = "running"
    setproctitle(run.name)
    print(OmegaConf.to_yaml(cfg))

    transforms = [InitTracker()]

    # a CompositeSpec is by default processed by a entity-based encoder
    # ravel it to use a MLP encoder instead
    if cfg.task.get("ravel_obs", False):
        transform = ravel_composite(base_env.observation_spec, ("agents", "observation"))
        transforms.append(transform)
    if cfg.task.get("ravel_obs_central", False):
        transform = ravel_composite(base_env.observation_spec, ("agents", "observation_central"))
        transforms.append(transform)

    # optionally discretize the action space or use a controller
    action_transform: str = cfg.task.get("action_transform", None)
    if action_transform is not None:
        if action_transform.startswith("multidiscrete"):
            nbins = int(action_transform.split(":")[1])
            transform = FromMultiDiscreteAction(nbins=nbins)
            transforms.append(transform)
        elif action_transform.startswith("discrete"):
            nbins = int(action_transform.split(":")[1])
            transform = FromDiscreteAction(nbins=nbins)
            transforms.append(transform)
        else:
            raise NotImplementedError(f"Unknown action transform: {action_transform}")

    env = TransformedEnv(base_env, Compose(*transforms)).train()
    env.set_seed(cfg.seed)

    try:
        policy = ALGOS[cfg.algo.name.lower()](
            cfg.algo,
            env.observation_spec,
            env.action_spec,
            env.reward_spec,
            device=base_env.device
        )
        checkpoint_path = cfg.get("checkpoint_path", None)
        if checkpoint_path and os.path.isfile(checkpoint_path):
            print(f"Loading checkpoint from {checkpoint_path}")
            checkpoint = torch.load(checkpoint_path, map_location=base_env.device)
            policy.load_state_dict(checkpoint)
            print("Checkpoint loaded successfully.")
        else:
            print("No checkpoint found, starting training from scratch.")
    except Exception as e:
        raise NotImplementedError(f"Algorithm: {cfg.algo.name} has error ({e})")

    # run.watch(policy, log="all",log_freq=128)

    frames_per_batch = env.num_envs * int(cfg.algo.train_every)
    total_frames = cfg.get("total_frames", -1) // frames_per_batch * frames_per_batch
    max_iters = cfg.get("max_iters", -1)
    eval_interval = cfg.get("eval_interval", -1)
    save_interval = cfg.get("save_interval", -1)

    stats_keys = [
        k for k in base_env.observation_spec.keys(True, True)
        if isinstance(k, tuple) and k[0]=="stats"
    ]
    episode_stats = EpisodeStats(stats_keys)
    collector = SyncDataCollector(
        env,
        policy=policy,
        frames_per_batch=frames_per_batch,
        total_frames=total_frames,
        device=cfg.sim.device,
        return_same_td=True,
    )

    @torch.no_grad()
    def evaluate(
        seed: int=0,
        exploration_type: ExplorationType=ExplorationType.MODE
    ):

        base_env.enable_render(True)
        base_env.eval()
        env.eval()
        env.set_seed(seed)

        render_callback = RenderCallback(interval=2)

        with set_exploration_type(exploration_type):
            trajs = env.rollout(
                max_steps=base_env.max_episode_length,
                policy=policy,
                callback=render_callback,
                auto_reset=True,
                break_when_any_done=False,
                return_contiguous=False,
            )
        base_env.enable_render(not cfg.headless)
        env.reset()

        done = trajs.get(("next", "done"))
        first_done = torch.argmax(done.long(), dim=1).cpu()

        def take_first_episode(tensor: torch.Tensor):
            indices = first_done.reshape(first_done.shape+(1,)*(tensor.ndim-2))
            return torch.take_along_dim(tensor, indices, dim=1).reshape(-1)

        traj_stats = {
            k: take_first_episode(v)
            for k, v in trajs[("next", "stats")].cpu().items()
        }

        info = {
            "eval/stats." + k: torch.mean(v.float()).item()
            for k, v in traj_stats.items()
        }

        # log video
        # Calculate fps with safety check to avoid None or zero values
        calculated_fps = 0.5 / (cfg.sim.dt * cfg.sim.substeps) if (cfg.sim.dt and cfg.sim.substeps) else 30.0
        # Ensure fps is a valid positive integer
        video_fps = int(max(1.0, float(calculated_fps)) if calculated_fps else 30.0)
        
        info["recording"] = wandb.Video(
            render_callback.get_video_array(axes="t c h w"),
            fps=video_fps,
            format="mp4"
        )

        # log distributions
        # df = pd.DataFrame(traj_stats)
        # table = wandb.Table(dataframe=df)
        # info["eval/return"] = wandb.plot.histogram(table, "return")
        # info["eval/episode_len"] = wandb.plot.histogram(table, "episode_len")

        return info

    # ========== 时间估计相关变量 ==========
    training_start_time = time.time()
    iter_times = []  # 记录每次迭代的时间
    rollout_times = []  # 记录每次数据收集的时间
    training_times = []  # 记录每次训练的时间
    
    def format_time(seconds):
        """将秒数格式化为易读的时间字符串"""
        if seconds < 60:
            return f"{seconds:.1f}s"
        elif seconds < 3600:
            return f"{seconds/60:.1f}min"
        elif seconds < 86400:
            return f"{seconds/3600:.1f}h"
        else:
            days = int(seconds // 86400)
            hours = (seconds % 86400) / 3600
            return f"{days}d {hours:.1f}h"
    
    def print_time_estimate(iter_num, current_frames, total_iters):
        """打印时间估计信息"""
        if len(iter_times) < 1:
            return
        
        # 计算平均迭代时间（使用最近10次迭代的平均值，更准确）
        recent_iter_times = iter_times[-min(10, len(iter_times)):]
        avg_iter_time = np.mean(recent_iter_times)
        
        # 计算已用时间
        elapsed_time = time.time() - training_start_time
        
        # 估计剩余时间
        remaining_iters = total_iters - iter_num - 1
        estimated_remaining_time = avg_iter_time * remaining_iters
        
        # 估计总时间
        estimated_total_time = elapsed_time + estimated_remaining_time
        
        # 计算平均rollout和training时间
        avg_rollout_time = np.mean(rollout_times[-min(10, len(rollout_times)):]) if rollout_times else 0
        avg_training_time = np.mean(training_times[-min(10, len(training_times)):]) if training_times else 0
        
        # 计算进度百分比
        progress_pct = (iter_num + 1) / total_iters * 100
        
        # 打印估计信息
        print("\n" + "="*80)
        print(f"Training Progress: {progress_pct:.1f}% ({iter_num+1}/{total_iters} iterations)")
        print(f"Frames: {current_frames}/{total_frames}")
        print("-"*80)
        print(f"Elapsed Time:        {format_time(elapsed_time)}")
        print(f"Estimated Remaining: {format_time(estimated_remaining_time)}")
        print(f"Estimated Total:     {format_time(estimated_total_time)}")
        print("-"*80)
        print(f"Avg Iteration Time:  {avg_iter_time:.2f}s")
        print(f"  - Rollout Time:    {avg_rollout_time:.2f}s ({avg_rollout_time/avg_iter_time*100:.1f}%)")
        print(f"  - Training Time:   {avg_training_time:.2f}s ({avg_training_time/avg_iter_time*100:.1f}%)")
        print(f"Rollout FPS:         {collector._fps:.1f}")
        print("="*80 + "\n")
    
    # ========================================
    
    # 重新初始化 pbar 以确保正确显示
    pbar = tqdm(collector, total=total_frames//frames_per_batch)
    # env.train()
    env.eval()
    
    # Track curriculum stage for curriculum learning
    previous_curriculum_stage = base_env.get_curriculum_stage()
    
    total_iters = total_frames // frames_per_batch if max_iters <= 0 else min(max_iters, total_frames // frames_per_batch)
    
    loop_start_time = time.time()
    for i, data in enumerate(pbar):
        iter_start_time = loop_start_time
        
        # 数据收集阶段
        # 实际上 enumerate 会阻塞等待数据返回，这段时间也是 rollout 的一部分
        current_time = time.time()
        rollout_time = current_time - iter_start_time
        rollout_times.append(rollout_time)

        info = {"env_frames": collector._frames, "rollout_fps": collector._fps}
        episode_stats.add(data.to_tensordict())

        if len(episode_stats) >= base_env.num_envs:
            stats = {
                "train/" + (".".join(k) if isinstance(k, tuple) else k): torch.mean(v.float()).item()
                for k, v in episode_stats.pop().items(True, True)
            }
            info.update(stats)
        
        # Update curriculum stage in environment based on total frames
        if hasattr(base_env, 'curriculum_enable') and base_env.curriculum_enable:
            stage_changed = base_env.update_curriculum_stage(collector._frames, total_frames)
            current_stage = base_env.get_curriculum_stage()
            
            # Update policy's curriculum stage
            if hasattr(policy, 'update_curriculum_stage'):
                policy_stage_changed = policy.update_curriculum_stage(current_stage)
                
                if policy_stage_changed:
                    print(f"[Training] Curriculum stage transition at {collector._frames} frames")
                    print(f"[Training] New stage: {current_stage}")
                    
                    # ===== 重要：阶段切换时重置环境 =====
                    print("[Training] Resetting all environments for new stage...")
                    # 重置所有环境
                    all_env_ids = torch.arange(base_env.num_envs, device=base_env.device)
                    base_env._reset_idx(all_env_ids)
                    
                    # 清空数据收集器的缓存（如果有的话）
                    # 注意：SyncDataCollector 使用 return_same_td=True，所以不需要特殊清理
                    # 但我们需要确保下一次收集的数据是新阶段的数据
                    
                    print("[Training] Environment reset complete")
                    
                    # Log stage change to wandb
                    info["curriculum/stage"] = current_stage
                    info["curriculum/stage_change"] = 1.0
            
            # Log current stage periodically
            info["curriculum/current_stage"] = current_stage
        
        # 训练阶段
        training_start = time.time()
        env.train()
        info.update(policy.train_op(data.to_tensordict()))
        env.eval()
        training_time = time.time() - training_start
        training_times.append(training_time)

        if eval_interval > 0 and i % eval_interval == 0:
            logging.info(f"Eval at {collector._frames} steps.")
            info.update(evaluate())
            # env.train()
            # base_env.train()

        if save_interval > 0 and i % save_interval == 0:
            ckpt_path = os.path.join(run.dir, f"checkpoint_{collector._frames}.pt")
            torch.save(policy.state_dict(), ckpt_path)
            logging.info(f"Step {i}: Saved checkpoint to {str(ckpt_path)}")

        run.log(info)
        print(OmegaConf.to_yaml({k: v for k, v in info.items() if isinstance(v, float)}))

        # 记录本次迭代时间
        loop_end_time = time.time()
        iter_time = loop_end_time - iter_start_time
        iter_times.append(iter_time)
        
        # 更新下一次循环的起点
        loop_start_time = loop_end_time
        
        # 每次迭代后打印时间估计
        print_time_estimate(i, collector._frames, total_iters)
        
        pbar.set_postfix({
            "rollout_fps": collector._fps, 
            "frames": collector._frames,
            "iter_time": f"{iter_time:.2f}s",
            "eta": format_time(np.mean(iter_times[-10:]) * (total_iters - i - 1)) if len(iter_times) > 0 else "N/A"
        })

        if max_iters > 0 and i >= max_iters - 1:
            break

    # 训练结束，打印最终统计
    total_training_time = time.time() - training_start_time
    print("\n" + "="*80)
    print("Training Completed!")
    print("="*80)
    print(f"Total Training Time: {format_time(total_training_time)}")
    print(f"Total Iterations:    {len(iter_times)}")
    print(f"Avg Iteration Time:  {np.mean(iter_times):.2f}s")
    print(f"  - Avg Rollout:     {np.mean(rollout_times):.2f}s")
    print(f"  - Avg Training:    {np.mean(training_times):.2f}s")
    print("="*80 + "\n")

    logging.info(f"Saving final checkpoint at {collector._frames} steps.")
    info = {"env_frames": collector._frames}
    run.log(info)

    try:
        ckpt_path = os.path.join(run.dir, "checkpoint_final.pt")
        torch.save(policy.state_dict(), ckpt_path)

        if cfg.get("upload_checkpoint", True):
            model_artifact = wandb.Artifact(
                f"{cfg.task.name}-{cfg.algo.name.lower()}",
                type="model",
                description=f"{cfg.task.name}-{cfg.algo.name.lower()}",
                metadata=dict(cfg))

            model_artifact.add_file(ckpt_path)
            wandb.save(ckpt_path)
            run.log_artifact(model_artifact)

        logging.info(f"Saved checkpoint to {str(ckpt_path)}")
    except AttributeError:
        logging.warning(f"Policy {policy} does not implement `.state_dict()`")

    if cfg.get("final_eval", True):
        run.log(evaluate())
    run.summary["training_phase"] = "completed"
    wandb.finish()

    simulation_app.close()


if __name__ == "__main__":
    main()
