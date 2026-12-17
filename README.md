# MAPPO-dMPC

Official code repository for:

**Efficient Flatness-Based Differentiable Predictive Control for Agile Drone Swarms via Multi-Agent Reinforcement Learning**

This repository provides the core implementation, task/algorithm YAML configurations, and training/evaluation scripts for **MAPPO-dMPC**, a bi-level multi-agent reinforcement learning (MARL) framework that embeds a GPU-batched, flatness-based differentiable affine linear quadratic tracking (LQT) layer inside decentralized MAPPO policies.

![System Architecture](figures/system_architecture.png)

## Overview

MAPPO-dMPC couples high-level decentralized coordination with analytical optimal control:

- **Outer loop (CTDE MAPPO):** Decentralized actor networks map local observations to task-decomposed, Cholesky-parameterized symmetric positive definite (SPD) state-cost blocks (`57`-D for full SPD, `30`-D for diagonal ablation) that jointly adapt composite reference trajectories and spatially coupled tracking penalties.
- **Inner loop (Flat-Space Affine LQT):** Exploiting quadrotor differential flatness, each agent solves a finite-horizon affine LQT problem in the `9`-D jerk-integrator space via a single GPU-batched backward Riccati recursion with reference-drift feedforward (`f_k, p_k`), followed by geometric attitude extraction and post-solve actuator clamping.
- **End-to-end differentiation:** Exact analytical gradients propagate through the Riccati recursion with respect to `Q`, `R`, and synthesized reference trajectories `x_ref`, paired with a smooth logarithmic pre-clip actuator-limit penalty during training.

## Training Efficiency Summary (RTX 4080, $2\times 10^8$ Steps)

All benchmarks in Table I of the paper were timed on a single workstation (Intel Core i9-13900KF CPU, NVIDIA RTX 4080 16 GB GPU, 64 GB RAM; 64 steps per environment + 4 PPO epochs):

| Horizon $H$ | MAPPO-dMPC Projected Time (h) | MAPPO-dMPC Speed (env steps/s) | Single-Env Forward Latency (s) |
| :---: | :---: | :---: | :---: |
| $H=2$  | **2.55** | **21,751 ± 306** | **0.0041** |
| $H=5$  | **3.34** | **16,636 ± 155** | **0.0046** |
| $H=10$ | **4.84** | **11,475 ± 85**  | **0.0056** |

At $H=10$, MAPPO-dMPC achieves **20.4×** higher end-to-end training throughput than unconstrained iterative nonlinear MPC (Acados, 98.58 h projected) and validates in 4.83 h per 200M steps (7.25 h for a completed 300M-step run).

## Repository Structure

```text
MAPPO-dMPC/
├── train.py                                      # Main MAPPO-dMPC training entry point
├── eval.py                                       # Deterministic multi-angle evaluation script
├── train.yaml                                    # Top-level Hydra config (budget, seed, logging)
├── cfg/
│   ├── algo/mpc_mappo.yaml                       # PPO hyperparameters, SPD & LQT solver flags
│   ├── base/{env_base.yaml, sim_base.yaml}       # Shared Isaac Sim / OmniDrones settings
│   └── task/
│       ├── FormationGateTraversal.yaml           # N=3 V-formation single swinging gate
│       ├── FormationGateTraversal_N5.yaml        # N=5 regular pentagon single swinging gate
│       └── FormationGateTraversal_N3_DoubleGate.yaml  # N=3 sequential dual swinging gates
└── omni_drones/
    ├── envs/formation_gate_traversal.py          # Swinging-gate swarm environment & actuator penalty
    └── learning/
        ├── mpc_mappo.py                          # CTDE MAPPO + Cholesky-SPD actor & critic
        └── mpc_components/
            ├── Mpc.py                            # Analytical affine LQT Riccati layer
            ├── diff_flatness.py                  # Flatness thrust & SO(3) attitude mapping
            └── observation_utils.py              # Multi-objective reference synthesis
```

## Requirements

- NVIDIA Isaac Sim 4.0 + OmniDrones environment (Python 3.10, PyTorch with CUDA)
- Install this package in editable mode inside your Isaac Sim / OmniDrones Python environment:

```bash
pip install -e .
```

## Reproduction Commands

### 1. Training

Nominal $N=3$ V-formation single swinging gate ($H=10$, 200M frames, 1,024 parallel envs, seed `0`):

```bash
python3 train.py task=FormationGateTraversal algo=mpc_mappo seed=0
```

Expanded swarm and multi-gate scenarios:

```bash
# N=5 regular pentagon formation
python3 train.py task=FormationGateTraversal_N5 algo=mpc_mappo seed=0

# N=3 sequential dual swinging gates
python3 train.py task=FormationGateTraversal_N3_DoubleGate algo=mpc_mappo seed=0
```

Ablation variants:

```bash
# Diagonal positive-definite weights without off-diagonal couplings (w/o SPD)
python3 train.py algo.use_spd_weights=false seed=0

# 57-D cost-parameter sampling without LQT backpropagation (No-LQR-Grad)
python3 train.py algo.sample_mpc_parameters=true algo.aux_loss_weight=0.0 seed=0
```

### 2. Deterministic Evaluation

Evaluate a trained checkpoint across the 60-episode multi-angle suite (`[-1 (random), 90, 60, 45, 30, 15]` degrees, 10 episodes each):

```bash
python3 eval.py \
  task=FormationGateTraversal \
  algo=mpc_mappo \
  checkpoint_path=/path/to/checkpoint_final.pt \
  seed=0 \
  eval_output_csv=outputs/eval_metrics.csv
```

To evaluate the $N=5$ or dual-gate checkpoints, pass `task=FormationGateTraversal_N5` or `task=FormationGateTraversal_N3_DoubleGate` accordingly.
