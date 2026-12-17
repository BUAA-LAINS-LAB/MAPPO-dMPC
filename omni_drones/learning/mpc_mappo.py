"""
正确的MPC-MAPPO实现，基于参考代码架构
MPC作为Actor网络的一部分，神经网络输出Q和R矩阵
遵循mappo_new.py的架构模式，使用__call__方法和TorchRL组件

新增改进方案：
1. 黎曼流形结构化权重学习 (Riemannian SPD Weight Learning)
2. 轨迹条件Critic (Trajectory-Conditioned Critic, TCC)
3. 哈密顿一致性约束 (Hamiltonian Consistency Constraint)
"""

import time
import torch
import torch.nn as nn
import torch.nn.functional as F
import einops
from torch.distributions import Normal, Independent
from typing import Dict, Tuple, Any, Optional, Union, Sequence
from omegaconf import DictConfig
from tensordict import TensorDict
from torchrl.data import CompositeSpec, TensorSpec, BoundedTensorSpec

# TorchRL imports for compatibility
from tensordict.nn import (
    TensorDictModule,
    TensorDictModuleBase,
    TensorDictSequential
)
from torchrl.modules import ProbabilisticActor
from einops.layers.torch import Rearrange

# from omni_drones.learning.utils.gae import GAE
from .ppo.common import GAE, make_mlp
from .utils.valuenorm import ValueNorm1
from .modules.distributions import IndependentNormal


from .mpc_components import MPC

def make_mlp1(num_units: Sequence[int,], activation=nn.LeakyReLU):
    layers = []
    for i, n in enumerate(num_units):
        if i == len(num_units) - 1:
            layers.append(nn.LazyLinear(n))
            layers.append(nn.Tanh())
        else:
            layers.append(nn.LazyLinear(n))
            layers.append(activation(0.7))
            layers.append(nn.LayerNorm(n))
    return nn.Sequential(*layers)

def make_mlp(num_units: Sequence[int,], activation=nn.LeakyReLU):
    layers = []
    for n in num_units:
        layers.append(nn.LazyLinear(n))
        layers.append(activation())
        layers.append(nn.LayerNorm(n))
    return nn.Sequential(*layers)

MPC_TERMINAL_KEYS = {"gate_terminal_ref", "formation_terminal_ref"}


class MPCACTLayer(nn.Module):
    """
    MPC-MAPPO算法实现，基于Policy Search for Model Predictive Control论文
    
    使用高阶决策变量进行门通过控制：
    1. 门通过参数：[gate_follow_weight, formation_weight, endpoint_weight]
    2. MPC权重：控制权重参数
    
    改进方案一：黎曼流形结构化权重学习 (Riemannian SPD Weight Learning)
    - 将Q矩阵从对角矩阵提升到SPD流形
    - 学习Cholesky分解因子L，使得 Q = L @ L^T
    - 允许表达状态之间的耦合关系（如为了穿门需要侧身飞行）
    
    支持批量处理和可微分反向传播
    """
    
    def __init__(
        self,
        observation_spec: CompositeSpec,
        action_dim: int = 4,
        hidden_dim: int = 256,
        mpc_horizon: int = 10,
        mpc_dt: float = 0.1,
        mpc_solver_type: str = 'flatmpc',
        device: Union[torch.device, str] = "cpu",
        use_spd_weights: bool = True,  # 方案一：是否使用SPD权重
        **mpc_kwargs
    ):
        super().__init__()
        self.observation_spec = observation_spec
        self.action_dim = action_dim
        self.hidden_dim = hidden_dim
        self.device = torch.device(device) if isinstance(device, str) else device
        
        # MPC配置
        self.mpc_horizon = mpc_horizon
        self.mpc_dt = mpc_dt
        self.mpc_solver_type = mpc_solver_type
        
        # === 方案一：SPD流形权重学习 ===
        self.use_spd_weights = use_spd_weights
        
        # 决策变量维度设计：
        # 原始：30维对角线权重
        # SPD模式：每个3x3 SPD矩阵需要6个参数(下三角)
        # 结构：Gate(Pos:6,Vel:6,Acc:6) + Form(Pos:6,Vel:6,Acc:6) + End(Pos:6,Vel:6,Acc:6) + Ctrl(3) = 57
        if use_spd_weights:
            # SPD参数：9个3x3下三角矩阵 + 3个控制权重
            self.decision_var_dim = 9 * 6 + 3  # = 57
        else:
            # 原始：30维对角线权重
            self.decision_var_dim = 30
        
        # 神经网络：使用LazyLinear自动推断输入维度
        self.q_r_net = nn.Sequential(
            nn.LazyLinear(512),
            nn.LayerNorm(512),
            nn.Mish(),
            nn.LazyLinear(1024),
            nn.LayerNorm(1024),
            nn.Mish(),
            nn.LazyLinear(512),
            nn.LayerNorm(512),
            nn.Mish(),
            nn.LazyLinear(256),
            nn.LayerNorm(256),
            nn.Mish(),
            nn.LazyLinear(self.decision_var_dim)  # mean + log_std
        )
        
        # 初始化MPC求解器
        self.mpc = MPC(
            T=mpc_horizon * mpc_dt,
            horizon=mpc_horizon,
            dt=mpc_dt, 
            mpc_x_dim=13,  # 状态维度：pos(3) + quat(4) + vel(3) + acc(3)
            action_dim=action_dim, 
            solver_type=mpc_solver_type,
            device=str(self.device),
            use_spd_weights=use_spd_weights,  # 传递SPD配置
            **mpc_kwargs
        )
        
        # Actor输出的动作标准差
        self.actor_std = nn.Parameter(torch.zeros(action_dim))
    
    def build_spd_matrix(self, raw_params: torch.Tensor) -> torch.Tensor:
        """
        方案一核心：从原始参数构建SPD矩阵
        
        使用Cholesky分解：Q = L @ L^T，保证正定性
        
        Args:
            raw_params: 下三角矩阵的6个非零元素 [batch_size, 6]
                       对应 L = [[l11, 0, 0], [l21, l22, 0], [l31, l32, l33]]
        Returns:
            Q: SPD矩阵 [batch_size, 3, 3]
        """
        batch_size = raw_params.shape[0]
        device = raw_params.device
        
        # 构建下三角矩阵L
        L = torch.zeros(batch_size, 3, 3, device=device)
        
        # 填充下三角元素
        # 对角线元素必须为正（使用softplus）
        L[:, 0, 0] = F.softplus(raw_params[:, 0]) + 1e-4  # l11
        L[:, 1, 0] = raw_params[:, 1]                      # l21
        L[:, 1, 1] = F.softplus(raw_params[:, 2]) + 1e-4  # l22
        L[:, 2, 0] = raw_params[:, 3]                      # l31
        L[:, 2, 1] = raw_params[:, 4]                      # l32
        L[:, 2, 2] = F.softplus(raw_params[:, 5]) + 1e-4  # l33
        
        # Q = L @ L^T 保证SPD
        Q = torch.bmm(L, L.transpose(1, 2))
        
        return Q, L
    
    def parse_spd_decision_vars(self, raw_z: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        解析SPD模式的决策变量
        
        Args:
            raw_z: 原始神经网络输出 [batch_size, 57]
            
        Returns:
            字典包含所有SPD Q矩阵和对角线权重
        """
        idx = 0
        result = {}
        
        # 9个3x3 SPD矩阵
        matrix_names = [
            'Q_gate_pos', 'Q_gate_vel', 'Q_gate_acc',
            'Q_form_pos', 'Q_form_vel', 'Q_form_acc',
            'Q_end_pos', 'Q_end_vel', 'Q_end_acc'
        ]
        
        for name in matrix_names:
            Q, L = self.build_spd_matrix(raw_z[:, idx:idx+6])
            result[name] = Q
            result[name + '_L'] = L  # 保存L用于可能的正则化
            idx += 6
        
        # 控制权重（3维对角线）
        result['R_ctrl'] = F.softplus(raw_z[:, idx:idx+3]) + 1e-4
        
        return result
    
    def forward(self, observation: Union[torch.Tensor, TensorDict]) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        简化的前向传播
        
        Args:
            observation: 结构化观测 TensorDict
            
        Returns:
            action_mean: MPC输出的动作均值 [batch_size, action_dim]
            action_std: 动作标准差 [batch_size, action_dim] 
            z: 决策变量（对角线形式，用于一致性loss）[batch_size, 30]
            x_pred: MPC预测轨迹
        """
        # 1. 展平所有观测为神经网络输入
        obs_flat = self._flatten_structured_obs(observation)
        
        # 2. 提取MPC状态
        quad_s0 = self._extract_quad_state(observation)
        
        # 3. 神经网络前向传播
        raw_z = self.q_r_net(obs_flat)
        
        if self.use_spd_weights:
            # 方案一：SPD模式
            spd_params = self.parse_spd_decision_vars(raw_z)
            
            # 将SPD矩阵转换为对角线形式（用于兼容现有代码和一致性loss）
            z = self._spd_to_diagonal(spd_params)
            
            # MPC求解（传递完整SPD参数）
            action_mean, x_pred = self.mpc(
                z, quad_s0, observation, 
                is_training=self.training,
                spd_params=spd_params
            )
        else:
            # 原始对角线模式
            z = F.softplus(raw_z) + 1e-4
            action_mean, x_pred = self.mpc(z, quad_s0, observation, is_training=self.training)
        
        # 6. 动作标准差
        action_std = torch.exp(self.actor_std).expand_as(action_mean)
        
        return action_mean, action_std, z, x_pred
    
    def _spd_to_diagonal(self, spd_params: Dict[str, torch.Tensor]) -> torch.Tensor:
        """
        将SPD参数转换为对角线权重（用于兼容性）
        提取每个SPD矩阵的对角线元素
        """
        diag_weights = []
        
        matrix_names = [
            'Q_gate_pos', 'Q_gate_vel', 'Q_gate_acc',
            'Q_form_pos', 'Q_form_vel', 'Q_form_acc',
            'Q_end_pos', 'Q_end_vel', 'Q_end_acc'
        ]
        
        for name in matrix_names:
            Q = spd_params[name]  # [batch_size, 3, 3]
            diag = torch.diagonal(Q, dim1=-2, dim2=-1)  # [batch_size, 3]
            diag_weights.append(diag)
        
        diag_weights.append(spd_params['R_ctrl'])
        
        return torch.cat(diag_weights, dim=-1)  # [batch_size, 30]

    def _flatten_structured_obs(self, observation: TensorDict) -> torch.Tensor:
        """
        展平结构化观测为向量
        
        Args:
            observation: 结构化观测，可能的形状：
                - 初始化：[batch_size, ...]
                - 训练：[batch_size, agent_dim, ...]
                
        Returns:
            obs_flat: 展平观测 [batch_size, total_obs_dim]
        """
        flat_parts = []
        
        # 按字典顺序处理键，确保一致性
        for key in sorted(k for k in observation.keys() if k not in MPC_TERMINAL_KEYS):
            val = observation[key]
            
            # 展平除第一维（batch）外的所有维度
            if val.dim() > 1:
                flat_val = val.flatten(start_dim=1)
                flat_parts.append(flat_val)
            else:
                flat_parts.append(val.unsqueeze(-1))
        
        return torch.cat(flat_parts, dim=-1)
    
    def _extract_quad_state(self, observation: TensorDict) -> torch.Tensor:
        """
        从观测中提取四旋翼状态用于MPC
        
        Args:
            observation: 结构化观测
            
        Returns:
            quad_s0: 四旋翼状态 [batch_size, 13]
                    包含：位置(3) + 四元数(4) + 线速度(3) + 加速度(3)
        """
        # 从 obs_self 提取状态
        obs_self = observation["obs_self"]  # shape: [batch_size, 1, 16] 或 [batch_size, 16]
        
        # 确保是 [batch_size, 16] 的形状
        if obs_self.dim() == 3:
            obs_self = obs_self.squeeze(1)  # 移除中间的1维
        
        # 提取前10维：位置(3) + 四元数(4) + 线速度(3)
        # obs_self的16维是：位置(3) + 线速度(3) + 四元数(4) + 角速度(3) + 加速度(3)
        # 重新排列为MPC期望的格式：位置(3) + 四元数(4) + 线速度(3) + 加速度(3)
        pos = obs_self[:, :3]           # 位置
        lin_vel = obs_self[:, 3:6]      # 线速度
        quat = obs_self[:, 6:10]        # 四元数
        # 角速度 obs_self[:, 10:13] 不需要传给MPC
        acc = obs_self[:, 13:16]        # 加速度
        
        # 组装为MPC期望的格式
        quad_s0 = torch.cat([pos, quat, lin_vel, acc], dim=-1)  # [batch_size, 13]
        
        return quad_s0


class MultiAgentMPCACTLayer(nn.Module):
    """多智能体MPC Actor层，按agent独立调用MPCACTLayer。
    
    优化策略：
    1. 神经网络部分：由于参数不共享，必须分别推理 (串行)。
    2. MPC求解部分：物理模型相同，可以合并数据一次性并行求解 (并行)。
    
    支持方案一：SPD流形权重学习
    """

    def __init__(
        self,
        num_agents: int,
        shared: bool,
        use_spd_weights: bool = True,
        sample_mpc_parameters: bool = False,
        mpc_parameter_std: float = 0.1,
        **mpc_kwargs,
    ):
        super().__init__()
        self.num_agents = num_agents
        self.shared = shared
        self.use_spd_weights = use_spd_weights
        self.sample_mpc_parameters = sample_mpc_parameters
        
        # 将SPD配置传递给子层
        mpc_kwargs['use_spd_weights'] = use_spd_weights
        
        if shared:
            self.shared_layer = MPCACTLayer(**mpc_kwargs)
            self.layers = None
        else:
            self.shared_layer = None
            self.layers = nn.ModuleList()
            for i in range(num_agents):
                layer_kwargs = dict(mpc_kwargs)
                # Ensure each agent has a unique codegen suffix to avoid acados codegen collisions
                if layer_kwargs.get("codegen_suffix") is None:
                    layer_kwargs["codegen_suffix"] = f"agent{i}"
                self.layers.append(MPCACTLayer(**layer_kwargs))

        if sample_mpc_parameters:
            layers = (self.shared_layer,) if shared else self.layers
            for layer in layers:
                layer.actor_std = nn.Parameter(
                    torch.full((layer.decision_var_dim,), mpc_parameter_std).log()
                )

    def forward(
        self, observation: TensorDict,
    ) -> Union[Tuple[torch.Tensor, torch.Tensor], Tuple[torch.Tensor, ...]]:
        raw_parameters = []
        scales = []
        for i in range(self.num_agents):
            layer = self.shared_layer if self.shared else self.layers[i]
            obs_flat = layer._flatten_structured_obs(observation[:, i])
            raw_parameters.append(layer.q_r_net(obs_flat))
            scales.append(layer.actor_std.exp().expand(observation.shape[0], -1))
        raw_z = torch.stack(raw_parameters, dim=1)
        scale = torch.stack(scales, dim=1)
        if self.sample_mpc_parameters:
            return raw_z, scale

        action, z, prediction = self.solve(observation, raw_z)
        return action, scale, z, prediction

    def solve(
        self, observation: TensorDict, raw_parameters: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Map raw per-agent cost parameters to batched controls and trajectories."""
        # observation shape: [Batch, Num_Agents, ...]
        batch_size = observation.shape[0]
        
        # === 1. MPC 参数和初始状态 ===
        zs = []
        quad_s0s = []
        obs_flats = []  # 用于 MPC 内部可能需要的完整观测
        spd_params_list = []  # 方案一：保存SPD参数
        
        for i in range(self.num_agents):
            agent_obs = observation[:, i]
            layer = self.shared_layer if self.shared else self.layers[i]
            
            quad_s0 = layer._extract_quad_state(agent_obs)
            raw_z = raw_parameters[:, i]
            
            if self.use_spd_weights:
                # 方案一：SPD模式
                spd_params = layer.parse_spd_decision_vars(raw_z)
                z = layer._spd_to_diagonal(spd_params)
                spd_params_list.append(spd_params)
            else:
                z = F.softplus(raw_z) + 1e-4
            
            zs.append(z)
            quad_s0s.append(quad_s0)
            obs_flats.append(agent_obs)

        # === 2. 数据合并 (Batching) ===
        # 将 [Batch, Dim] 的列表合并为 [Batch * Num_Agents, Dim]
        z_stack = torch.cat(zs, dim=0)          
        quad_s0_stack = torch.cat(quad_s0s, dim=0)
        
        # 合并 TensorDict
        obs_stack = torch.cat(obs_flats, dim=0)
        
        # 合并SPD参数（如果使用）
        spd_params_stack = None
        if self.use_spd_weights and spd_params_list:
            spd_params_stack = {}
            for key in spd_params_list[0].keys():
                spd_params_stack[key] = torch.cat([p[key] for p in spd_params_list], dim=0)

        # === 3. MPC 并行求解 ===
        # 使用第一个 layer 的 MPC 求解器实例
        # 因为所有 Agent 的物理模型 (dt, mass, g) 都是一样的
        solver_layer = self.shared_layer if self.shared else self.layers[0]
        
        # 调用 MPC (is_training 决定是否计算梯度)
        # 输入维度: [Batch * Num_Agents, ...]
        action_mean_stack, x_pred_stack = solver_layer.mpc(
            z_stack, 
            quad_s0_stack, 
            obs_stack, 
            is_training=self.training and not self.sample_mpc_parameters,
            spd_params=spd_params_stack
        )
        
        # === 4. 结果拆分与重组 ===
        # [Batch * Num_Agents, Dim] -> [Num_Agents, Batch, Dim] -> [Batch, Num_Agents, Dim]
        action_mean = action_mean_stack.view(self.num_agents, batch_size, -1).transpose(0, 1) # -> [Batch, N, Dim]
        
        # x_pred_stack: [Horizon, Batch*N, Dim]
        horizon = x_pred_stack.shape[0]
        dim = x_pred_stack.shape[2]
        
        # [Horizon, Batch*N, Dim] -> [Horizon, N, B, Dim]
        x_pred = x_pred_stack.view(horizon, self.num_agents, batch_size, dim)
        
        # Output [B, N, H, D] to be compatible with TensorDict
        x_pred = x_pred.permute(2, 1, 0, 3)

        # z 也需要还原形状
        z = z_stack.view(self.num_agents, batch_size, -1).transpose(0, 1)

        return action_mean, z, x_pred


def init_(module):
    """权重初始化函数"""
    if isinstance(module, nn.Linear) or isinstance(module, nn.Conv2d):
        print(f"init weight of {module}")
        nn.init.kaiming_normal_(module.weight, nonlinearity='relu')
        if module.bias is not None:
            nn.init.constant_(module.bias, 0)




class MPCMAPPO():
    """
    MPC-MAPPO实现，遵循mappo_new.py的架构模式
    支持不共享Actor的逻辑
    
    新增改进方案：
    - 方案一：SPD流形权重学习
    - 方案二：轨迹条件Critic (TCC)
    - 方案三：哈密顿一致性约束 (HJB Loss)
    """
    
    def __init__(
        self,
        cfg: DictConfig,
        observation_spec: CompositeSpec,
        action_spec: TensorSpec,
        reward_spec: TensorSpec,
        device: str = "cpu",
    ):
        # super().__init__()
        self.cfg = cfg
        self.device = torch.device(device)
        self.observation_spec = observation_spec
        self.action_spec = action_spec
        self.reward_spec = reward_spec

        print(f"cfg in MPCMAPPO: {cfg}")
        
        # PPO配置
        self.entropy_coef = cfg.get("entropy_coef", 0.001)
        self.policy_loss_weight = cfg.get("policy_loss_weight", 1.0)
        self.value_loss_weight = cfg.get("value_loss_weight", 1.0)
        self.aux_loss_weight = cfg.get("aux_loss_weight", 0.1)
        self.clip_param = cfg.get("clip_param", 0.1)
        self.ppo_epochs = cfg.get("ppo_epochs", 15)
        self.num_minibatches = cfg.get("num_minibatches", 1)
        self.max_grad_norm = cfg.get("max_grad_norm", 5.0)
        
        # === 新增Loss权重配置 ===
        # 方案三：HJB一致性Loss权重
        self.hjb_loss_weight = cfg.get("hjb_loss_weight", 0.1)
        # 折扣因子（用于HJB Loss）
        self.gamma = cfg.get("gamma", 0.99)
        
        # [修复] 移除可学习的 cost_scale，防止坍塌到 0
        # self.log_cost_scale = nn.Parameter(torch.tensor(0.0)) 
        
        # 方案一：是否使用SPD权重
        self.use_spd_weights = cfg.get("use_spd_weights", True)
        self.sample_mpc_parameters = cfg.get("sample_mpc_parameters", False)
        self.policy_action_key = (
            "sampled_mpc_parameters" if self.sample_mpc_parameters else ("agents", "action")
        )
        parameter_std = float(cfg.get("mpc_parameter_std", 0.1))
        if self.sample_mpc_parameters:
            if not 0.0 < parameter_std < float("inf"):
                raise ValueError("mpc_parameter_std must be finite and positive")
            if self.aux_loss_weight != 0 or self.hjb_loss_weight != 0:
                raise ValueError("Parameter-space PPO requires aux_loss_weight=0 and hjb_loss_weight=0")
        self.mpc_parameter_std = parameter_std
        # 方案二：是否使用轨迹条件Critic
        self.use_trajectory_conditioned_critic = cfg.get("use_trajectory_conditioned_critic", True)
        
        # 损失函数配置
        self.critic_loss_fn = nn.HuberLoss(delta=10)
        
        # GAE
        self.gae = GAE(0.99, 0.95)
        
        # 从action_spec提取agent数量和动作维度
        if not action_spec.ndim >= 2:
            raise ValueError("Please use PPOPolicy for single-agent environments.")
        
        self.num_agents, self.action_dim = action_spec.shape[-2:]
        
        # MPC Horizon（用于方案二轨迹编码）
        self.mpc_horizon = getattr(cfg, 'mpc_horizon', 10)
        
        # 构建网络
        self._build_networks()

        # 计算固定的训练batch size
        self.fixed_training_batch_size = self._calculate_fixed_batch_size(cfg)
        print(f"Fixed training batch size: {self.fixed_training_batch_size}")

    def _calculate_fixed_batch_size(self, cfg: DictConfig) -> int:
        """根据配置计算固定的训练batch size"""
        # 从配置中获取参数
        num_envs = getattr(cfg, 'num_envs', 1024)
        train_every = getattr(cfg, 'train_every', 64)
        num_minibatches = getattr(cfg, 'num_minibatches', 16)

        print("num envs: ", num_envs)
        print("train every: ", train_every)
        print("num minibatches: ", num_minibatches)
        # 如果直接指定了固定batch size，使用它
        if hasattr(cfg, 'fixed_training_batch_size'):
            return cfg.fixed_training_batch_size
        
        # 否则根据rollout参数计算
        total_rollout_size = num_envs * train_every  # 1024 * 64 = 65536
        calculated_batch_size = total_rollout_size // num_minibatches  # 65536 // 16 = 4096
        
        # 考虑到is_init过滤可能减少样本数量，使用保守估计
        conservative_batch_size = int(calculated_batch_size * 0.95)  # 减少5%作为缓冲
        
        return conservative_batch_size

    def _init_actor_weights(self, actor_module):
        """
        为MPC权重网络设置物理合理的初始值
        这对基于Jerk的控制至关重要，否则初始惩罚过大导致无人机不动
        
        方案一扩展：支持SPD权重模式（57维输出）
        """
        # 找到 MPCACTLayer 中的 q_r_net 的最后一层
        use_spd = self.use_spd_weights
        
        def init_layer_bias(m):
            if isinstance(m, MPCACTLayer):
                last_linear = m.q_r_net[-1] # 获取最后一层 LazyLinear
                
                # 目标初始值 (Physical Priors)
                # Softplus(b) ≈ val
                
                # 计算对应的 Bias 值 (Softplus 的逆: b = log(exp(y) - 1))
                def inv_softplus(y):
                    if y > 20: return y
                    return torch.log(torch.exp(torch.tensor(y)) - 1 + 1e-6).item()

                if use_spd:
                    # 方案一：SPD模式，57维输出
                    # 每个SPD矩阵用6个Cholesky参数：[L11, L21, L22, L31, L32, L33]
                    # 9个SPD矩阵 × 6参数 = 54维 + 3维控制权重 = 57维
                    
                    # SPD矩阵初始化：使对角线较大（确保正定且对角占主导）
                    # L = [[L11, 0, 0], [L21, L22, 0], [L31, L32, L33]]
                    # Q = L @ L.T
                    # 为了得到近似对角线矩阵，设置L为接近对角矩阵
                    
                    bias = torch.zeros(57)
                    
                    # 目标对角值
                    val_pos = 7.0   # sqrt(50) ≈ 7 -> 对角线约50
                    val_vel = 2.2   # sqrt(5) ≈ 2.2 -> 对角线约5  
                    val_acc = 0.3   # sqrt(0.1) ≈ 0.3 -> 对角线约0.1
                    val_ctrl = 0.1  # sqrt(0.01) = 0.1 -> 控制权重约0.01
                    
                    # 对角Cholesky因子初始化（非对角设为0）
                    # 每6个参数：[L11, L21, L22, L31, L32, L33]
                    # 对角元素在索引 0, 2, 5
                    
                    def set_spd_bias(start_idx, diag_val):
                        bias[start_idx + 0] = inv_softplus(diag_val)  # L11
                        bias[start_idx + 1] = 0.0  # L21 (off-diagonal, init to 0)
                        bias[start_idx + 2] = inv_softplus(diag_val)  # L22
                        bias[start_idx + 3] = 0.0  # L31 (off-diagonal)
                        bias[start_idx + 4] = 0.0  # L32 (off-diagonal)
                        bias[start_idx + 5] = inv_softplus(diag_val)  # L33
                    
                    # Gate: Pos(0-5), Vel(6-11), Acc(12-17)
                    set_spd_bias(0, val_pos)
                    set_spd_bias(6, val_vel)
                    set_spd_bias(12, val_acc)
                    
                    # Formation: Pos(18-23), Vel(24-29), Acc(30-35)
                    set_spd_bias(18, val_pos)
                    set_spd_bias(24, val_vel)
                    set_spd_bias(30, val_acc)
                    
                    # Endpoint: Pos(36-41), Vel(42-47), Acc(48-53)
                    set_spd_bias(36, val_pos)
                    set_spd_bias(42, val_vel)
                    set_spd_bias(48, val_acc)
                    
                    # Control weights (54-56)
                    bias[54:57] = inv_softplus(val_ctrl)
                    
                else:
                    # 原始对角线模式，30维输出
                    # 1. Gate/Formation/Endpoint Position Weights (Q_pos) -> 期望大 (e.g., 50.0)
                    val_pos = 50.0
                    # 2. Velocity Weights (Q_vel) -> 期望中等 (e.g., 5.0)
                    val_vel = 5.0
                    # 3. Acceleration Weights (Q_acc) -> 期望小 (e.g., 0.1)
                    val_acc = 0.1
                    # 4. Control (Jerk) Weights (R) -> 期望极小 (e.g., 0.01)
                    val_ctrl = 0.01 
                    
                    bias = torch.zeros(30)
                    
                    # 设置 Bias
                    bias[0:3] = inv_softplus(val_pos)   # Gate Pos
                    bias[3:6] = inv_softplus(val_vel)   # Gate Vel
                    bias[6:9] = inv_softplus(val_acc)   # Gate Acc
                    
                    bias[9:12] = inv_softplus(val_pos)  # Form Pos
                    bias[12:15] = inv_softplus(val_vel) # Form Vel
                    bias[15:18] = inv_softplus(val_acc) # Form Acc
                    
                    bias[18:21] = inv_softplus(val_pos) # End Pos
                    bias[21:24] = inv_softplus(val_vel) # End Vel
                    bias[24:27] = inv_softplus(val_acc) # End Acc
                    
                    bias[27:30] = inv_softplus(val_ctrl) # Control (Jerk)
                
                # 应用 Bias
                with torch.no_grad():
                    last_linear.bias.copy_(bias)
                    # 权重设为较小的值，减少初始噪声
                    last_linear.weight.mul_(0.01)
                
                mode_str = "SPD (57-dim)" if use_spd else "Diagonal (30-dim)"
                print(f"Initialized MPC Actor with physical priors [{mode_str}]: Low Jerk Penalty, High Pos Reward.")

        actor_module.apply(init_layer_bias)
    
    def _build_networks(self):
        """构建Actor和Critic网络，支持不共享Actor
        
        方案二扩展：添加轨迹编码器，实现Trajectory-Conditioned Critic
        """
        # 获取观测维度
        obs_dim = self._get_obs_dim()
        fake_input = self.observation_spec.zero()
        
        # 获取Agent观测Spec
        if ("agents", "observation") in self.observation_spec.keys(True):
            agent_obs_spec = self.observation_spec[("agents", "observation")]
        else:
            agent_obs_spec = self.observation_spec
            
        # 构建MPC Actor模块（支持共享/非共享）
        share_actor = self.cfg.get("share_actor", False)
        if share_actor:
            print("sharing actor parameters, using single MPCACTLayer across agents")
        else:
            print(f"not sharing actor parameters, creating {self.num_agents} MPCACTLayer instances")

        self.mpc_actor_layer = MultiAgentMPCACTLayer(
            num_agents=self.num_agents,
            shared=share_actor,
            use_spd_weights=self.use_spd_weights,  # 方案一配置
            sample_mpc_parameters=self.sample_mpc_parameters,
            mpc_parameter_std=self.mpc_parameter_std,
            observation_spec=agent_obs_spec,
            action_dim=self.action_dim,
            hidden_dim=256,
            mpc_horizon=getattr(self.cfg, 'mpc_horizon', 5),
            mpc_dt=getattr(self.cfg, 'mpc_dt', 0.016),
            mpc_solver_type=getattr(self.cfg, 'mpc_solver_type', 'flatmpc'),
            lqt_feedforward=getattr(self.cfg, 'lqt_feedforward', True),
            device=self.device
        )

        # 将MPC Actor包装为TensorDictModule
        out_keys = ["loc", "scale"]
        if not self.sample_mpc_parameters:
            out_keys.extend(["z", ("agents", "info", "predicted_trajectory")])
        actor_module = TensorDictModule(
            self.mpc_actor_layer,
            in_keys=[("agents", "observation")],
            out_keys=out_keys,
        ).to(self.device)

        # 使用完整fake_input初始化Lazy层
        fake_input = self.observation_spec.zero()
        actor_module(fake_input)
        # actor_module.apply(init_)
        self._init_actor_weights(actor_module)
        
        # 创建ProbabilisticActor
        self.actor = ProbabilisticActor(
            module=actor_module,  # type: ignore
            in_keys=["loc", "scale"],
            out_keys=[self.policy_action_key],
            distribution_class=IndependentNormal,
            return_log_prob=True
        ).to(self.device)
        
        # 构建Critic网络
        # Critic通常使用中心化观测，这里我们暂时保持原样，如果中心化观测也未展平，需要类似处理
        # 假设 ravel_obs_central 也是 False
        # Critic网络目前是简单的MLP，如果输入是结构化的，也需要展平
        # 为了简单起见，我们可以在Critic前面加一个展平层或者修改Critic
        # 这里我们假设Critic仍然接受展平输入，或者我们手动展平
        
        # 检查 observation_central 是否结构化
        central_spec = self.observation_spec[("agents", "observation_central")]
        critic_input_dim = 0
        if isinstance(central_spec, (CompositeSpec, TensorDict)):
             # 计算维度
             for key in central_spec.keys():
                 spec = central_spec[key]
                 if len(spec.shape) > 2:
                     critic_input_dim += spec.shape[2:].numel()
                 else:
                     critic_input_dim += spec.shape[-1]
        else:
             critic_input_dim = central_spec.shape[-1]

        # === 方案二：轨迹条件Critic (TCC) ===
        # Critic不仅看当前状态，还看Actor的MPC规划轨迹
        # 这解决了Credit Assignment问题
        
        # 轨迹编码器：将MPC预测轨迹编码为特征向量
        trajectory_feature_dim = 64  # 轨迹特征维度
        trajectory_state_dim = 13  # MPC预测的状态维度 (pos:3, quat:4, vel:3, acc:3)
        
        class TrajectoryEncoder(nn.Module):
            """
            方案二核心：轨迹编码器
            将MPC规划的未来轨迹编码为特征向量
            使用1D CNN处理时序信息
            """
            def __init__(self, state_dim, horizon, feature_dim, num_agents):
                super().__init__()
                self.state_dim = state_dim
                self.horizon = horizon
                self.feature_dim = feature_dim
                self.num_agents = num_agents
                
                # 1D CNN 处理轨迹时序
                self.conv_layers = nn.Sequential(
                    nn.Conv1d(state_dim, 64, kernel_size=3, padding=1),
                    nn.ReLU(),
                    nn.Conv1d(64, 128, kernel_size=3, padding=1),
                    nn.ReLU(),
                    nn.AdaptiveAvgPool1d(1)  # 全局池化
                )
                
                # 投影到特征空间
                self.projection = nn.Linear(128, feature_dim)
                
            def forward(self, trajectory):
                """
                Args:
                    trajectory: [batch, num_agents, horizon, state_dim] 或 [batch, horizon, state_dim]
                Returns:
                    features: [batch, num_agents, feature_dim] 或 [batch, feature_dim]
                """
                original_shape = trajectory.shape
                
                if trajectory.dim() == 4:
                    # [B, N, H, D] -> [B*N, H, D]
                    B, N, H, D = trajectory.shape
                    trajectory = trajectory.reshape(B * N, H, D)
                elif trajectory.dim() == 3:
                    B, H, D = trajectory.shape
                    N = 1
                else:
                    raise ValueError(f"Unexpected trajectory shape: {trajectory.shape}")
                
                # [B*N, H, D] -> [B*N, D, H] for Conv1d
                x = trajectory.transpose(1, 2)
                
                # CNN编码
                x = self.conv_layers(x)  # [B*N, 128, 1]
                x = x.squeeze(-1)  # [B*N, 128]
                
                # 投影
                features = self.projection(x)  # [B*N, feature_dim]
                
                if len(original_shape) == 4:
                    features = features.reshape(B, N, -1)
                
                return features
        
        self.trajectory_encoder = TrajectoryEncoder(
            state_dim=trajectory_state_dim,
            horizon=self.mpc_horizon + 1,  # H+1 个状态点
            feature_dim=trajectory_feature_dim,
            num_agents=self.num_agents
        ).to(self.device)
        
        # 修改Critic：输入 = obs + trajectory_features
        class TrajectoryConditionedCriticNet(nn.Module):
            """
            方案二：轨迹条件Critic
            Critic输入不仅是当前观测，还包含MPC规划的轨迹特征
            V(s, τ_plan) ≈ E[Σγ^t r_t | s, Plan]
            """
            def __init__(self, input_dim, trajectory_feature_dim, num_agents, use_tcc=True):
                super().__init__()
                self.use_tcc = use_tcc
                self.trajectory_feature_dim = trajectory_feature_dim
                self.num_agents = num_agents
                
                # 主网络：处理观测+轨迹特征
                self.net = nn.Sequential(
                    make_mlp([512, 1024, 512, 256, 128, 64]),
                    nn.LazyLinear(num_agents),
                    Rearrange("... -> ... 1")
                )
                self.input_dim = input_dim
                
            def forward(self, obs, trajectory_features=None):
                """
                Args:
                    obs: 结构化观测或展平观测
                    trajectory_features: 轨迹特征 [B, N, feature_dim] (可选)
                """
                if isinstance(obs, (TensorDict, dict)):
                    # 判断是初始化还是训练模式
                    first_key = list(obs.keys())[0] if hasattr(obs, 'keys') else sorted(obs.keys())[0]
                    first_val = obs[first_key]
                    
                    flat_parts = []
                    if first_val.ndim >= 4:
                        # 训练模式: 保留 [num_envs, num_agents]
                        for key in sorted(obs.keys()):
                            val = obs[key]
                            batch_shape = val.shape[:2]
                            feature_shape = val.shape[2:]
                            flat_feat = int(torch.prod(torch.tensor(feature_shape)).item())
                            val = val.reshape(*batch_shape, flat_feat)
                            flat_parts.append(val)
                    else:
                        # 初始化模式: 只保留第一个batch维度
                        for key in sorted(obs.keys()):
                            val = obs[key]
                            if val.dim() > 1:
                                val = val.reshape(val.shape[0], -1)
                            flat_parts.append(val)
                    obs_flat = torch.cat(flat_parts, dim=-1)
                else:
                    obs_flat = obs
                
                # 方案二：拼接轨迹特征（TCC）
                if self.use_tcc:
                    # 当trajectory_features为None时，创建零张量来保持维度一致
                    if trajectory_features is None:
                        # 根据obs_flat的形状创建对应的零填充
                        if obs_flat.dim() == 3:
                            zero_features = torch.zeros(*obs_flat.shape[:2], self.num_agents * self.trajectory_feature_dim,
                                                       device=obs_flat.device, dtype=obs_flat.dtype)
                        else:
                            batch_size = obs_flat.shape[0]
                            # trajectory_feature_dim * num_agents = 64 * 3 = 192 (展平后)
                            zero_features = torch.zeros(batch_size, self.num_agents * self.trajectory_feature_dim, 
                                                       device=obs_flat.device, dtype=obs_flat.dtype)
                        obs_flat = torch.cat([obs_flat, zero_features], dim=-1)
                    else:
                        # 确保维度匹配
                        if trajectory_features.dim() == 2 and obs_flat.dim() == 3:
                            # [B, feat_dim] -> [B, N, feat_dim]
                            trajectory_features = trajectory_features.unsqueeze(1).expand(-1, obs_flat.shape[1], -1)
                        elif trajectory_features.dim() == 3 and obs_flat.dim() == 2:
                            # 初始化模式：obs_flat是[B, features], trajectory_features是[B, N, feat_dim]
                            # 将trajectory_features展平为[B, N*feat_dim]
                            B, N, F = trajectory_features.shape
                            trajectory_features = trajectory_features.reshape(B, N * F)
                        obs_flat = torch.cat([obs_flat, trajectory_features], dim=-1)
                
                return self.net(obs_flat)

        # 自定义Critic模块，处理结构化输入
        class CriticNet(nn.Module):
            def __init__(self, input_dim, num_agents):
                super().__init__()
                self.net = nn.Sequential(
                    make_mlp([512, 1024, 512, 256, 128, 64]),
                    nn.LazyLinear(num_agents),
                    Rearrange("... -> ... 1")
                )
                self.input_dim = input_dim
                
            def forward(self, obs, trajectory_features=None):
                if isinstance(obs, (TensorDict, dict)):
                    # 判断是初始化还是训练模式
                    first_key = list(obs.keys())[0] if hasattr(obs, 'keys') else sorted(obs.keys())[0]
                    first_val = obs[first_key]
                    
                    flat_parts = []
                    if first_val.ndim >= 4:
                        # 训练模式: 保留 [num_envs, num_agents]
                        for key in sorted(obs.keys()):
                            val = obs[key]
                            batch_shape = val.shape[:2]
                            feature_shape = val.shape[2:]
                            flat_feat = int(torch.prod(torch.tensor(feature_shape)).item())
                            val = val.reshape(*batch_shape, flat_feat)
                            flat_parts.append(val)
                    else:
                        # 初始化模式: 只保留第一个batch维度
                        for key in sorted(obs.keys()):
                            val = obs[key]
                            if val.dim() > 1:
                                val = val.reshape(val.shape[0], -1)
                            flat_parts.append(val)
                    obs = torch.cat(flat_parts, dim=-1)
                return self.net(obs)

        # 选择使用轨迹条件Critic还是普通Critic
        if self.use_trajectory_conditioned_critic:
            print("Using Trajectory-Conditioned Critic (TCC) - Improvement #2")
            self.tcc_critic_net = TrajectoryConditionedCriticNet(
                critic_input_dim, 
                trajectory_feature_dim, 
                self.num_agents,
                use_tcc=True
            ).to(self.device)
            
            # 包装为TensorDictModule - 支持轨迹条件输入
            class TCCCriticWrapper(nn.Module):
                """TCC Critic包装器，支持从TensorDict中读取观测和轨迹
                
                可以接受两种调用方式：
                1. forward(obs_central, predicted_trajectory) - 两个独立参数
                2. forward(tensordict_or_obs) - TensorDict会自动提取轨迹，普通obs则轨迹为None
                """
                def __init__(self, critic_net, trajectory_encoder):
                    super().__init__()
                    self.critic_net = critic_net
                    self.trajectory_encoder = trajectory_encoder
                    
                def forward(self, obs_central, predicted_trajectory=None):
                    """
                    Args:
                        obs_central: 中心化观测 (TensorDict 或 dict-like)
                        predicted_trajectory: MPC预测轨迹 [B, N, H+1, state_dim]
                    
                    如果obs_central是TensorDict且包含predicted_trajectory键，
                    会自动提取轨迹（除非显式传入predicted_trajectory）
                    """
                    # 如果obs_central是TensorDict，直接从中提取轨迹
                    if predicted_trajectory is None and hasattr(obs_central, 'get'):
                        # 严格检查是否为TensorDict格式，如果不符合预期则让错误自然抛出
                        traj_key = ("agents", "info", "predicted_trajectory")
                        if hasattr(obs_central, 'keys') and traj_key in obs_central.keys(True):
                            predicted_trajectory = obs_central.get(traj_key)
                    
                    # 编码轨迹
                    trajectory_features = None
                    if predicted_trajectory is not None:
                        trajectory_features = self.trajectory_encoder(predicted_trajectory)
                    
                    return self.critic_net(obs_central, trajectory_features)
            
            self.tcc_wrapper = TCCCriticWrapper(self.tcc_critic_net, self.trajectory_encoder).to(self.device)
            
            # 创建一个自定义的TensorDictModule来正确使用TCC
            # 关键修复：使用tcc_wrapper而非普通CriticNet
            class TCCTensorDictModule(nn.Module):
                """自定义TensorDict模块，正确传递轨迹给TCC Critic"""
                def __init__(self, tcc_wrapper, obs_key, traj_key):
                    super().__init__()
                    self.tcc_wrapper = tcc_wrapper
                    self.obs_key = obs_key
                    self.traj_key = traj_key
                    self.module = tcc_wrapper  # 兼容性：用于直接访问module
                    
                def forward(self, tensordict):
                    # 从tensordict提取观测
                    obs_central = tensordict.get(self.obs_key, None)
                    # 从tensordict提取轨迹（如果存在）
                    predicted_trajectory = tensordict.get(self.traj_key, None)
                    
                    # 调用TCC wrapper
                    state_value = self.tcc_wrapper(obs_central, predicted_trajectory)
                    
                    # 设置输出
                    tensordict.set("state_value", state_value)
                    return tensordict
            
            self.critic = TCCTensorDictModule(
                self.tcc_wrapper,
                obs_key=("agents", "observation_central"),
                traj_key=("agents", "info", "predicted_trajectory")
            ).to(self.device)
        else:
            self.critic = TensorDictModule(
                CriticNet(critic_input_dim, self.num_agents),
                [("agents", "observation_central")], ["state_value"]
            ).to(self.device)
        
        # 初始化critic
        if self.use_trajectory_conditioned_critic:
            # 对于TCC模式，需要特殊处理初始化
            # 1. 先用fake_input初始化内部网络
            # 注意：fake_traj的batch维度必须与fake_input一致
            batch_size = fake_input.batch_size[0]  # 从fake_input获取batch size
            fake_traj = torch.zeros(batch_size, self.num_agents, self.mpc_horizon + 1, trajectory_state_dim, device=self.device)
            fake_input.set(("agents", "info", "predicted_trajectory"), fake_traj)
            self.critic(fake_input)
            
            # 2. 分别对各组件应用权重初始化
            self.tcc_critic_net.apply(init_)
            self.trajectory_encoder.apply(init_)
        else:
            self.critic(fake_input)
            self.critic.apply(init_)
        
        # 构建优化器 - 包含轨迹编码器参数
        actor_params = list(self.actor.parameters())
        critic_params = list(self.critic.parameters())
        
        if self.use_trajectory_conditioned_critic:
            # TCC模式下，确保所有相关参数都加入优化器
            # 注意：tcc_wrapper的参数已经包含在self.critic中
            # 但我们需要确保trajectory_encoder和tcc_critic_net也被优化
            # 由于tcc_wrapper引用了这些组件，它们的参数应该已经包含在内
            # 但为了安全起见，我们显式添加
            critic_params = list(self.tcc_wrapper.parameters())
        
        # 方案三：将可学习的cost_scale加入critic优化器
        # 这样HJB Loss可以同时优化Critic和cost scale
        # [修复] 移除 cost_scale
        # critic_params.append(self.log_cost_scale)
        
        self.actor_opt = torch.optim.Adam(actor_params, lr=5e-4)
        self.critic_opt = torch.optim.Adam(critic_params, lr=5e-4)
        self.value_norm = ValueNorm1(input_shape=1).to(self.device)
    
    def _get_obs_dim(self) -> int:
        """计算观测维度"""
        if isinstance(self.observation_spec, CompositeSpec):
            if ("agents", "observation") in self.observation_spec.keys(True):
                obs_spec = self.observation_spec[("agents", "observation")]
                if isinstance(obs_spec, CompositeSpec):
                    obs_dim = 0
                    for key in set(obs_spec.keys()) - MPC_TERMINAL_KEYS:
                        spec = obs_spec[key]
                        if hasattr(spec, 'shape'):
                            obs_dim += spec.shape.numel() // spec.shape[0] if len(spec.shape) > 1 else spec.shape[-1]
                else:
                    obs_dim = obs_spec.shape[-1]
            elif "observation" in self.observation_spec.keys():
                obs_dim = self.observation_spec["observation"].shape[-1]
            else:
                obs_dim = sum([spec.shape[-1] for spec in self.observation_spec.values()])
        else:
            obs_dim = self.observation_spec.shape[-1]
        
        return obs_dim
    
    def _build_optimizers(self):
        """构建优化器"""
        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=5e-4)
        self.critic_opt = torch.optim.Adam(self.critic.parameters(), lr=5e-4)
    
    def __call__(self, tensordict: TensorDict) -> TensorDict:
        """
        前向传播，用于数据收集阶段（推理模式）
        在此模式下，MPC计算不需要梯度以提高效率和避免内存问题
        """
        # print("MPCMAPPO.__call__ called (inference mode)")
        start_time = time.time()
        
        # 设置为推理模式：禁用梯度计算以提高效率
        with torch.no_grad():
            # 确保actor模块在推理模式
            self.actor.eval()
            self.critic.eval()
            t0 = time.perf_counter()
            # print("tensordict before actor:", tensordict)
            # 执行actor前向传播（MPC计算在此处进行，无梯度）
            tensordict.update(self.actor(tensordict))
            if self.sample_mpc_parameters:
                action, z, prediction = self.mpc_actor_layer.solve(
                    tensordict[("agents", "observation")], tensordict[self.policy_action_key]
                )
                tensordict.set(("agents", "action"), action)
                tensordict.set("z", z)
                tensordict.set(("agents", "info", "predicted_trajectory"), prediction)
            # print("tensordict after actor:", tensordict)
            t1 = time.perf_counter()
            inference_time = t1 - t0
            tensordict.set("inference_time", torch.full(tensordict.shape, inference_time, device=self.device, dtype=torch.float32))

            # 计算critic值（用于后续的GAE计算）
            self.critic(tensordict)
        print("MPCMAPPO.__call__ completed in {:.6f} seconds".format(time.time() - start_time))
        return tensordict
    
    def train_op(self, tensordict: TensorDict) -> Dict[str, float]:
        """
        训练操作，遵循mappo_new.py的模式
        在此模式下，确保MPC计算启用梯度以支持可微分优化
        """
        print("MPCMAPPO.train_op called (training mode)")
        
        # 确保模型在训练模式（启用梯度计算）
        self.actor.train()
        self.critic.train()
        
        next_tensordict = tensordict["next"]
        with torch.no_grad():
            next_values = self.critic(next_tensordict)["state_value"]
        
        rewards = tensordict[("next", "agents", "reward")]
        dones = tensordict[("next", "terminated")]
        dones = einops.repeat(dones, "t n 1 -> t n a 1", a=self.num_agents)
        values = tensordict["state_value"]
        values = self.value_norm.denormalize(values)
        next_values = self.value_norm.denormalize(next_values)

        adv, ret = self.gae(rewards, dones, values, next_values)
        adv_mean = adv.mean()
        adv_std = adv.std()
        adv = (adv - adv_mean) / adv_std.clip(1e-7)
        self.value_norm.update(ret)
        ret = self.value_norm.normalize(ret)

        tensordict.set("adv", adv)
        tensordict.set("ret", ret)

        # print("tensordict:", tensordict)

        start_time_epoch = time.time()
        infos = []
        for epoch in range(self.ppo_epochs):
            batch = make_batch(tensordict, 
                               self.num_minibatches,
                               target_batch_size=self.fixed_training_batch_size)
            for minibatch in batch:
                start_time_minibatch = time.time()
                infos.append(self._update(minibatch))
                # print(f"Epoch {epoch+1}/{self.ppo_epochs}, minibatch train updated in {time.time() - start_time_minibatch:.4f} seconds")
        # print(f"Epochs {self.ppo_epochs}, total train updated in {time.time() - start_time_epoch:.4f} seconds")

        # 正确处理infos的聚合
        if infos:
            infos_dict = {}
            for key in infos[0].keys():
                values = [info[key] for info in infos]
                if isinstance(values[0], torch.Tensor):
                    infos_dict[key] = torch.stack(values).mean().item()
                else:
                    infos_dict[key] = sum(values) / len(values)
            return infos_dict
        else:
            return {}

    def _update(self, tensordict: TensorDict) -> Dict[str, torch.Tensor]:
        """执行单个mini-batch的更新，优化了计算效率
        
        包含三个改进方案：
        - 方案一：SPD权重（在Actor forward中实现）
        - 方案二：轨迹条件Critic（在Critic forward中实现）
        - 方案三：哈密顿一致性约束 HJB Loss（在此函数中实现）
        """
        
        dist = self.actor.get_dist(tensordict)
        log_probs = dist.log_prob(tensordict[self.policy_action_key])
        entropy = dist.entropy().mean()

        adv = tensordict["adv"]
        ratio = torch.exp(log_probs - tensordict["sample_log_prob"]).unsqueeze(-1)
        surr1 = adv * ratio
        surr2 = adv * ratio.clamp(1.-self.clip_param, 1.+self.clip_param)
        policy_loss = - torch.mean(torch.min(surr1, surr2)) * self.action_dim
        # Match the entropy bonus per coordinate across the two policy spaces.
        entropy_scale = self.action_dim / dist.event_shape.numel()
        entropy_loss = -self.entropy_coef * entropy * entropy_scale

        b_values = tensordict["state_value"]
        b_returns = tensordict["ret"]
        
        if self.sample_mpc_parameters:
            aux_loss = b_values.new_zeros(())
            hjb_loss = b_values.new_zeros(())
        else:
            aux_loss, hjb_loss = self._consistency_losses(tensordict)

        # 计算 Full Batch 的 Value (用于 PPO Update)
        values = self.critic(tensordict)["state_value"]

        values_clipped = b_values + (values - b_values).clamp(
            -self.clip_param, self.clip_param
        )
        value_loss_clipped = self.critic_loss_fn(b_returns, values_clipped)
        value_loss_original = self.critic_loss_fn(b_returns, values)
        value_loss = torch.max(value_loss_original, value_loss_clipped)

        policy_loss = self.policy_loss_weight * policy_loss
        value_loss = self.value_loss_weight * value_loss
        aux_loss = self.aux_loss_weight * aux_loss
        hjb_loss = self.hjb_loss_weight * hjb_loss

        loss = (
            policy_loss
            + value_loss
            + entropy_loss
            + aux_loss
            + hjb_loss
        )
        self.actor_opt.zero_grad()
        self.critic_opt.zero_grad()
        loss.backward()
        actor_grad_norm = nn.utils.clip_grad.clip_grad_norm_(self.actor.parameters(), self.max_grad_norm)
        critic_grad_norm = nn.utils.clip_grad.clip_grad_norm_(self.critic.parameters(), self.max_grad_norm)
        self.actor_opt.step()
        self.critic_opt.step()
        explained_var = 1 - F.mse_loss(values, b_returns) / b_returns.var()

        return {
            "policy_loss": policy_loss,
            "value_loss": value_loss,
            "entropy": entropy,
            "aux_loss": aux_loss,
            "hjb_loss": hjb_loss,
            "total_loss": loss,
            "actor_grad_norm": actor_grad_norm,
            "critic_grad_norm": critic_grad_norm,
            "explained_var": explained_var,
            # 方案三：监控cost_scale的学习进度
            # "cost_scale": torch.exp(self.log_cost_scale).item()
        }

    def _consistency_losses(self, tensordict: TensorDict):
        """Evaluate the differentiable policy's optional consistency objectives."""
        # === 优化点 1: 合并 Critic 计算 (部分合并) ===
        # 我们需要计算 Value Loss (Full Batch) 和 Aux Loss (Subset Batch)
        
        # 优化点 2: 辅助 Loss 下采样 (Subsampling)
        aux_sample_size = 128
        batch_size = tensordict.shape[0]
        
        if batch_size > aux_sample_size:
            indices = torch.randperm(batch_size, device=self.device)[:aux_sample_size]
            obs_central_subset = tensordict[("agents", "observation_central")][indices]
            z_subset = tensordict["z"][indices]
            x_pred_subset = tensordict[("agents", "info", "predicted_trajectory")][indices] if ("agents", "info", "predicted_trajectory") in tensordict.keys(True) else None
            action_subset = tensordict[("agents", "action")][indices]
        else:
            obs_central_subset = tensordict[("agents", "observation_central")]
            z_subset = tensordict["z"]
            x_pred_subset = tensordict.get(("agents", "info", "predicted_trajectory"), None)
            action_subset = tensordict[("agents", "action")]

        # 构建用于求导的输入 (Subset)
        critic_input_data = {}
        drones_tensor = None
        for key in obs_central_subset.keys():
            val = obs_central_subset.get(key).detach()
            if key == "drones":
                val.requires_grad_(True)
                drones_tensor = val
            critic_input_data[key] = val
            
        critic_input = TensorDict(
            critic_input_data,
            batch_size=obs_central_subset.batch_size,
            device=obs_central_subset.device
        )

        # 计算 Aux Loss 用的 Value (Subset)
        # TCC模式：传入x_pred_subset作为轨迹条件
        critic_output_subset = self.critic.module(critic_input, x_pred_subset)
        
        # === 辅助 Loss: Hessian Matching (优化版) ===
        aux_loss = torch.tensor(0.0, device=self.device)
        
        if drones_tensor is not None:
            values_sum = critic_output_subset.sum()
            
            # 优化点 3: create_graph=False
            grads = torch.autograd.grad(values_sum, drones_tensor, create_graph=False)[0]
            
            # 4. 提取梯度幅值
            grad_pos = grads[..., 0:3].abs().mean(dim=-1, keepdim=True)
            grad_vel = grads[..., 3:6].abs().mean(dim=-1, keepdim=True)
            grad_acc = grads[..., 13:16].abs().mean(dim=-1, keepdim=True)
            
            # 5. 匹配 Actor 输出的 MPC 权重 (使用 Subset)
            z = z_subset
            
            q_gate_pos = z[..., 0:3].mean(dim=-1, keepdim=True)
            q_gate_vel = z[..., 3:6].mean(dim=-1, keepdim=True)
            q_gate_acc = z[..., 6:9].mean(dim=-1, keepdim=True)

            q_form_pos = z[..., 9:12].mean(dim=-1, keepdim=True)
            q_form_vel = z[..., 12:15].mean(dim=-1, keepdim=True)
            q_form_acc = z[..., 15:18].mean(dim=-1, keepdim=True)
            
            q_end_pos = z[..., 18:21].mean(dim=-1, keepdim=True)
            q_end_vel = z[..., 21:24].mean(dim=-1, keepdim=True)
            q_end_acc = z[..., 24:27].mean(dim=-1, keepdim=True)
            
            def normalize_safe(x): return (x - x.mean()) / (x.std() + 1e-6)
            
            # Target 必须 detach
            target_pos = normalize_safe(grad_pos.detach())
            loss_pos = F.mse_loss(normalize_safe(q_gate_pos), target_pos) + \
                       F.mse_loss(normalize_safe(q_form_pos), target_pos) + \
                       F.mse_loss(normalize_safe(q_end_pos), target_pos)

            target_vel = normalize_safe(grad_vel.detach())
            loss_vel = F.mse_loss(normalize_safe(q_gate_vel), target_vel) + \
                       F.mse_loss(normalize_safe(q_form_vel), target_vel) + \
                       F.mse_loss(normalize_safe(q_end_vel), target_vel)

            target_acc = normalize_safe(grad_acc.detach())
            loss_acc = F.mse_loss(normalize_safe(q_gate_acc), target_acc) + \
                       F.mse_loss(normalize_safe(q_form_acc), target_acc) + \
                       F.mse_loss(normalize_safe(q_end_acc), target_acc)
            
            aux_loss = (loss_pos + loss_vel + loss_acc) / 3.0

        # === 方案三：哈密顿一致性约束 (Hamiltonian Consistency Constraint) ===
        # 基于HJB方程：V(x_t) - γV(x_{t+1}^*) ≈ L_MPC(x_t, u^*, z)
        # 即 Critic预测的价值下降 应该等于 MPC计算的瞬时代价
        hjb_loss = torch.tensor(0.0, device=self.device)
        
        if self.hjb_loss_weight > 0 and x_pred_subset is not None:
            hjb_loss = self._compute_hjb_loss(
                critic_input, 
                x_pred_subset, 
                z_subset, 
                action_subset
            )

        return aux_loss, hjb_loss

    def _compute_hjb_loss(self, obs_central, x_pred, z, action) -> torch.Tensor:
        """
        方案三核心：计算哈密顿一致性约束 Loss
        
        基于HJB方程（离散Bellman形式）：
        V(x_t) = L_MPC(x_t, u^*, z) + γ V(x_{t+1}^*)
        
        其中：
        - V(x_t): Critic预测的当前状态价值
        - L_MPC: Actor构造的MPC瞬时代价（(x-x_ref)^T Q (x-x_ref) + u^T R u）
        - x_{t+1}^*: MPC预测的下一步状态
        - γ: 折扣因子
        
        Loss: ||V(x_t) - γV(x_{t+1}^*) - L_MPC||²
        
        Args:
            obs_central: 当前中心化观测 TensorDict
            x_pred: MPC预测轨迹 [B, N, H+1, 13] (pos:3, quat:4, vel:3, acc:3)
            z: MPC权重参数 [B, N, 30]
            action: 执行的动作 [B, N, 4]
            
        Returns:
            hjb_loss: HJB一致性Loss标量
        """
        #         [修复版]
        # 只更新 Actor (z)，不更新 Critic。
        # 强制 MPC 的内部代价 L_MPC 去匹配 Critic 发现的价值差分 (Temporal Difference)。
        # 1. 计算当前状态的Critic值
        # [修复] Detach Critic，防止 HJB Loss 破坏 Value Function 的学习
        with torch.no_grad():
            v_curr = self.critic.module(obs_central, x_pred)  # [B, N, 1]
        
        # 2. 从MPC预测中提取下一步状态，构建用于Critic的观测
        # x_pred: [B, N, H+1, 13]
        # 使用预测的第二个状态 (index=1) 作为next state
        if x_pred is not None and x_pred.shape[2] > 1:
            x_next_pred = x_pred[:, :, 1, :]  # [B, N, 13]
            
            # 构建下一步状态的观测（简化版：直接使用预测状态）
            # 这里需要将预测状态转换为Critic可接受的格式
            # 由于Critic使用obs_central，我们需要模拟构建
            
            # 简化处理：用预测状态的关键信息更新当前观测
            next_obs_data = {}
            for key in obs_central.keys():
                val = obs_central.get(key).clone()
                if key == "drones":
                    # 更新drones状态：pos(0:3), vel(3:6), quat(6:10), omega(10:13), acc(13:16)
                    # 从x_pred: pos(0:3), quat(3:7), vel(7:10), acc(10:13)
                    B, N, _ = x_next_pred.shape
                    # 保持原有观测结构，但更新状态信息
                    if val.dim() >= 3:
                        # 提取并重组预测状态到观测格式
                        pred_pos = x_next_pred[:, :, 0:3]
                        pred_quat = x_next_pred[:, :, 3:7]
                        pred_vel = x_next_pred[:, :, 7:10]
                        pred_acc = x_next_pred[:, :, 10:13]
                        
                        # 更新val中的对应位置
                        val = val.detach().clone()
                        val[..., 0:3] = pred_pos
                        val[..., 3:6] = pred_vel
                        val[..., 6:10] = pred_quat
                        val[..., 13:16] = pred_acc
                next_obs_data[key] = val.detach()
            
            next_obs = TensorDict(
                next_obs_data,
                batch_size=obs_central.batch_size,
                device=obs_central.device
            )
            
            # 3. 计算预测下一状态的Critic值
            # 使用从t=1开始的预测轨迹作为下一状态的轨迹条件
            x_pred_shifted = x_pred[:, :, 1:, :]  # [B, N, H, 13] 从第二个时间步开始
            
            # [修复] Detach Critic
            with torch.no_grad():
                v_next_pred = self.critic.module(next_obs, x_pred_shifted)  # [B, N, 1]
            
            # 4. 提取参考轨迹（用于计算跟踪误差）
            # obs_central包含 gate_future 和 formation_future，格式为 [B, 1, H*9]
            # 我们需要第一个时间步的参考点 [B, N, 9]
            gate_future = obs_central.get("gate_future", None)
            formation_future = obs_central.get("formation_future", None)
            
            if gate_future is not None and formation_future is not None:
                # gate_future: [B, 1, H*9] -> [B, 9] (第一个时间步)
                # 取第一个时间步的参考
                B = gate_future.shape[0]
                if gate_future.ndim == 4:
                    gate_ref_t0 = gate_future[:, 0, 0, :9]  # [B, 9]
                    form_ref_t0 = formation_future[:, 0, 0, :9]  # [B, 9]
                else:
                    gate_ref_t0 = gate_future[:, 0, :9]  # [B, 9]
                    form_ref_t0 = formation_future[:, 0, :9]  # [B, 9]
                
                # 对每个agent广播 (简化：使用门位置作为主要参考)
                N = x_pred.shape[1]
                x_ref = gate_ref_t0.unsqueeze(1).expand(B, N, 9)  # [B, N, 9]
            else:
                # 如果没有参考轨迹，使用None（将计算绝对代价）
                x_ref = None
            
            # 5. 计算MPC瞬时代价 L_MPC = (x-x_ref)^T Q (x-x_ref) + u^T R u
            l_mpc = self._compute_mpc_running_cost(x_pred[:, :, 0, :], action, z, x_ref=x_ref)  # [B, N, 1]
            
            # 6. HJB一致性：V(x_t) - γ V(x_{t+1}^*) ≈ L_MPC
            # [修复] 移除 cost_scale，让 z 自动学习匹配 Value 的量级
            
            # 计算 Critic 预测的单步“回报” (Advantage-like)
            estimated_step_reward = v_curr - self.gamma * v_next_pred
            
            # 我们希望 L_MPC (正数) 与 estimated_step_reward (可能是正或负) 建立联系
            # 尝试匹配幅值：
            hjb_loss = F.mse_loss(l_mpc, torch.abs(estimated_step_reward))
            
            return hjb_loss
        
        return torch.tensor(0.0, device=self.device)
    
    def _compute_mpc_running_cost(self, x_curr, u, z, x_ref=None) -> torch.Tensor:
        """
        计算MPC瞬时代价：L = (x - x_ref)^T Q (x - x_ref) + u^T R u
        
        修复：正确计算跟踪误差而非绝对状态的二次型
        
        其中Q和R由Actor输出的z决定
        
        Args:
            x_curr: 当前状态 [B, N, 13] (pos:3, quat:4, vel:3, acc:3)
            u: 控制动作 [B, N, 4]
            z: MPC权重 [B, N, 30]
            x_ref: 参考状态 [B, N, 9] (pos:3, vel:3, acc:3)，如果为None则参考为0
            
        Returns:
            cost: 瞬时代价 [B, N, 1]
        """
        # 提取位置、速度、加速度
        # x_curr: [pos(0:3), quat(3:7), vel(7:10), acc(10:13)]
        pos = x_curr[..., 0:3]
        vel = x_curr[..., 7:10]
        acc = x_curr[..., 10:13]
        
        # 计算跟踪误差（关键修复）
        if x_ref is not None:
            # x_ref: [pos_ref(0:3), vel_ref(3:6), acc_ref(6:9)]
            pos_ref = x_ref[..., 0:3]
            vel_ref = x_ref[..., 3:6]
            acc_ref = x_ref[..., 6:9]
            
            pos_err = pos - pos_ref
            vel_err = vel - vel_ref
            acc_err = acc - acc_ref
        else:
            # 如果没有参考轨迹，使用原点作为参考（向后兼容）
            raise ValueError("x_ref must be provided when using reference tracking cost")
        
        # z结构: [gate_pos(3), gate_vel(3), gate_acc(3), 
        #         form_pos(3), form_vel(3), form_acc(3),
        #         end_pos(3), end_vel(3), end_acc(3), ctrl(3)]
        
        # 聚合所有权重（简化：取所有pos/vel/acc权重的均值）
        Q_pos = (z[..., 0:3] + z[..., 9:12] + z[..., 18:21]) / 3.0  # [B, N, 3]
        Q_vel = (z[..., 3:6] + z[..., 12:15] + z[..., 21:24]) / 3.0  # [B, N, 3]
        Q_acc = (z[..., 6:9] + z[..., 15:18] + z[..., 24:27]) / 3.0  # [B, N, 3]
        R = z[..., 27:30]  # [B, N, 3] (只有3维控制权重)
        
        # 状态代价：对角化计算 err^T Q err = sum(Q_diag * err^2)
        state_cost = (Q_pos * pos_err ** 2).sum(dim=-1) + \
                     (Q_vel * vel_err ** 2).sum(dim=-1) + \
                     (Q_acc * acc_err ** 2).sum(dim=-1)
        
        # 控制代价：只对前3个控制维度加权（第4个是yaw率）
        # u: [B, N, 4] -> [thrust, wx, wy, wz]
        control_cost = (R * u[..., :3] ** 2).sum(dim=-1)
        
        # 总代价
        total_cost = state_cost + control_cost
        
        # 不在这里归一化，而是由可学习的cost_scale在_compute_hjb_loss中处理
        # 这样可以让网络自动学习如何对齐MPC cost和Critic Value的scale
        
        return total_cost.unsqueeze(-1)  # [B, N, 1]

    def state_dict(self):
        """返回模型状态字典，用于保存检查点"""
        state = {
            'actor': self.actor.state_dict(),
            'critic': self.critic.state_dict(),
            'actor_opt': self.actor_opt.state_dict(),
            'critic_opt': self.critic_opt.state_dict(),
            'value_norm': self.value_norm.state_dict() if hasattr(self.value_norm, 'state_dict') else None,
            # [修复] 移除 cost_scale
            # 'log_cost_scale': self.log_cost_scale.data
        }
        
        # 方案二：保存轨迹编码器
        if self.use_trajectory_conditioned_critic:
            state['trajectory_encoder'] = self.trajectory_encoder.state_dict()
            state['tcc_critic_net'] = self.tcc_critic_net.state_dict()
        
        return state
    
    def load_state_dict(self, state_dict):
        """加载模型状态字典，用于恢复检查点"""
        self.actor.load_state_dict(state_dict['actor'])
        self.critic.load_state_dict(state_dict['critic'])
        self.actor_opt.load_state_dict(state_dict['actor_opt'])
        self.critic_opt.load_state_dict(state_dict['critic_opt'])
        
        if state_dict.get('value_norm') is not None and hasattr(self.value_norm, 'load_state_dict'):
            self.value_norm.load_state_dict(state_dict['value_norm'])
        
        # [修复] 移除 cost_scale
        # if 'log_cost_scale' in state_dict:
        #     self.log_cost_scale.data = state_dict['log_cost_scale']
        
        # 方案二：加载轨迹编码器
        if self.use_trajectory_conditioned_critic:
            if 'trajectory_encoder' in state_dict:
                self.trajectory_encoder.load_state_dict(state_dict['trajectory_encoder'])
            if 'tcc_critic_net' in state_dict:
                self.tcc_critic_net.load_state_dict(state_dict['tcc_critic_net'])
        
        print("Successfully loaded MPCMAPPO checkpoint")


def make_batch(tensordict: TensorDict, num_minibatches: int, target_batch_size: Optional[int] = None):
    """创建真正固定大小的mini-batches，确保训练时batch size不变"""
    start_time = time.time()
    tensordict = tensordict.reshape(-1)
    
    # 第一步：过滤掉 is_init=True 的样本
    if "is_init" in tensordict.keys():
        valid_mask = ~tensordict["is_init"].squeeze(-1)
        valid_tensordict = tensordict[valid_mask]
        # print(f"Filtered {(~valid_mask).sum().item()} is_init samples, remaining: {valid_tensordict.shape[0]}")
    else:
        valid_tensordict = tensordict
    
    total_valid_samples = valid_tensordict.shape[0]
    
    # 第二步：计算或使用指定的目标batch size
    if target_batch_size is None:
        target_batch_size = total_valid_samples // num_minibatches
    
    total_target_samples = target_batch_size * num_minibatches
    
    # 第三步：处理样本数量不足的情况
    if total_valid_samples < total_target_samples:
        # 方案A：通过重复采样到目标数量
        repeat_factor = (total_target_samples + total_valid_samples - 1) // total_valid_samples
        
        # 使用简单的重复策略替代TensorDict.stack
        # 方案A：通过重复采样到目标数量
        repeat_factor = (total_target_samples + total_valid_samples - 1) // total_valid_samples
        
        # 使用索引重复的方式来扩展数据
        repeat_indices = torch.arange(total_valid_samples, device=valid_tensordict.device).repeat(repeat_factor)
        expanded_data = valid_tensordict[repeat_indices]
        
        # 随机选择目标数量的样本
        indices = torch.randperm(expanded_data.shape[0], device=expanded_data.device)[:total_target_samples]
        final_tensordict = expanded_data[indices]
        
        # print(f"Padded with repetition: {total_valid_samples} -> {total_target_samples}")
        
    elif total_valid_samples > total_target_samples:
        # 方案B：随机选择目标数量的样本
        indices = torch.randperm(total_valid_samples, device=valid_tensordict.device)[:total_target_samples]
        final_tensordict = valid_tensordict[indices]
        
        # print(f"Randomly sampled: {total_valid_samples} -> {total_target_samples}")
        
    else:
        # 刚好相等
        final_tensordict = valid_tensordict
        # print(f"Perfect match: {total_target_samples} samples")
    
    # 第四步：随机打乱并分成固定大小的batches
    perm = torch.randperm(total_target_samples, device=final_tensordict.device)
    final_tensordict = final_tensordict[perm]
    
    # 重新整形为固定大小的batches
    final_tensordict = final_tensordict.reshape(num_minibatches, target_batch_size)
    
    # print(f"Created {num_minibatches} batches of size {target_batch_size} each ,used time: {time.time() - start_time}")
    
    for i in range(num_minibatches):
        yield final_tensordict[i]
