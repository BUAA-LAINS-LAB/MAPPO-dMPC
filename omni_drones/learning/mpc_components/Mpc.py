"""Flatness-based differentiable MPC used by MAPPO-dMPC."""
import time
import torch
from torch import nn
from typing import Optional
from tensordict import TensorDict
from .diff_flatness import FlatnessMPCSolver
from .observation_utils import observation_extractor
from torch.autograd import Function

# ### 思路三：通信/共识 MPC（最理想但最复杂）

# 这是分布式 MPC 的终极形态。

# **原理：**
# 1.  智能体 $i$ 广播自己的预测轨迹 $X_i(0 \dots N)$ 给邻居。
# 2.  智能体 $j$ 接收到邻居轨迹后，将其作为已知参数代入自己的 MPC 优化中。
# 3.  迭代多次直到收敛。

# **缺点：**
# *   计算量巨大，通信延迟高，不适合实时性要求高的无人机集群（尤其是基于强化学习的端到端训练）。
# *   **不建议**在当前的 MAPPO-MPC 架构中使用，因为这会破坏 RL 的训练效率。

# ---


class QuadrotorMpcFunction(Function):
    """
    自定义PyTorch函数，实现可微分的MPC求解器
    支持批处理和梯度计算
    """
    
    @staticmethod
    def forward(ctx, x0, Q_q, dynamics_expr, ca_x, ca_u,
                thrust_min, thrust_max, w_max_xy, w_max_yaw,
                T, dt, quad_dynamics, gz=9.81, is_training=False, code_export_suffix: Optional[str]=None):
        """
        前向传播：求解MPC问题
        
        Args:
            ctx: PyTorch上下文，用于保存反向传播需要的数据
            x0: 初始状态 [batch_size, s_dim]
            Q_diag: 状态二次权重对角线元素 [s_dim]
            R_diag: 控制二次权重对角线元素 [u_dim]
            q: 线性控制权重 [u_dim]
            r: 线性状态权重 [s_dim]
            dynamics_expr: CasADi动力学表达式
            ca_x, ca_u: CasADi符号变量
            thrust_min, thrust_max: 推力约束
            w_max_xy, w_max_yaw: 角速度约束
            T: 预测时域
            dt: 时间步长
            quad_dynamics: 四旋翼动力学模型
            gz: 重力加速度
            is_training: 是否计算灵敏度
            
        Returns:
            u_pred: 最优控制动作 [batch_size, u_dim]
            x_pred: 预测轨迹 [horizon+1, batch_size, s_dim]
        """

        # 开始计时
        # total_start_time = time.time()

        # 转换为NumPy数组
        x0_np = x0.detach().cpu().numpy()

        Q_q_np = Q_q.detach().cpu().numpy()

        # print("Q_diag is: ", Q_diag)
        # Q_diag_np = Q_diag.detach().cpu().numpy()
        # # print("R_diag is: ", R_diag)
        # R_diag_np = R_diag.detach().cpu().numpy()
        # q_np = q.detach().cpu().numpy()
        # r_np = r.detach().cpu().numpy()
        # print("x0_np is: ", x0_np.shape)
        # print("Q_diag_np is: ", Q_diag_np.shape)
        # print("R_diag_np is: ", R_diag_np.shape)
            
        # 计算批量大小和维度
        batch_size = x0_np.shape[0]
        # print("batch size and is_training is:", batch_size, is_training)

        # Handle dimensions correctly:
        # If Q_diag is [batch_size, n_state], maintain the batch dimension
        # Otherwise assume it's [n_state]

        s_dim = x0_np.shape[1]  # For batch-specific Q
        u_dim = 4

        N_horizon = int(T/dt)
        # assert N_horizon == Q_diag_np.shape[1], "Q_diag must have the same horizon length as T/dt"
        
        # 设置控制约束
        u_lower = np.array([thrust_min, -w_max_xy, -w_max_xy, -w_max_yaw])
        u_upper = np.array([thrust_max, w_max_xy, w_max_xy, w_max_yaw])
        
        # 创建动力学模型
        start_time = time.time()
        dynamics = NonlinearDiscreteDynamics(
            f_pytorch=quad_dynamics,  # PyTorch模型
            f_casadi_expr=dynamics_expr,  # CasADi表达式
            x=ca_x,
            u=ca_u,
            dt=dt
        )
        # print(f"Dynamics creation time: {time.time() - start_time:.4f} seconds")

        # 创建成本函数
        start_time = time.time()

        # 注意：此处的 cost 对象是占位符，实际成本函数通过距离参数传递
        # 系统使用基于论文的距离成本函数，不是传统的二次成本
        # 真正的成本参数通过 set_p_global_and_precompute_dependencies 传递
        # 每个时间步需要16维参数：gate_center(3) + goal_position(3) + formation_target(3) + 
        #                          gate_pass_weight(1) + gate_follow_weight(1) + formation_weight(1) + control_weights(4)
        cost = QuadraticCost(
            Q=np.eye(s_dim),      # 占位符：单位矩阵 [10, 10]
            R=np.eye(u_dim),      # 占位符：单位矩阵 [4, 4]  
            r=np.zeros(s_dim),    # 占位符：零向量 [10]
            q=np.zeros(u_dim)     # 占位符：零向量 [4]
        )
        
        # 创建控制约束
        control_bounds = ControlBounds(
            u_lower=u_lower,
            u_upper=u_upper
        )
        
        # 创建最优控制问题
        problem = ControlBoundedOcp(
            dynamics=dynamics,
            cost=cost,
            control_bounds=control_bounds,
            N_horizon=N_horizon
        )

        # 优化求解器配置
        solver_options = {
            # "qp_solver": "FULL_CONDENSING_QPOASES", 
            "nlp_solver_type": "SQP", 
            # "nlp_solver_type": "SQP_RTI",  # 实时迭代，速度最快，适合RL训练
            "qp_solver": "PARTIAL_CONDENSING_HPIPM",
            # "nlp_solver_type": "SQP_RTI", 
            "qp_solver_iter_max": 50,               # 减少最大迭代次数
            "qp_solver_warm_start": 0,               # 启用热启动
            "nlp_solver_max_iter": 100,              # 减少SQP迭代次数
            # "nlp_solver_max_iter": 1,
            "print_level": 0,                      # 禁用打印
            "sim_method_num_steps": 1,             # 最小积分步数
            "sim_method_num_stages": 2,            # 使用RK2而不是RK4
            "levenberg_marquardt": 0.1,            # 增大正则化参数提高稳定性和速度
            "with_batch_functionality": True, # 启用批处理功能
            "tol": 1e-3,
            "integrator_type": "DISCRETE"
        }
        
        
        # 如果需要计算灵敏度，添加相关设置
        if is_training:
            solver_options.update({
                "with_solution_sens_wrt_params": True,
                # "with_value_sens_wrt_params": True,
                "hessian_approx": "EXACT",
                "qp_solver_cond_ric_alg": 0,
                "qp_solver_ric_alg": 1,
                "levenberg_marquardt": 0.0,
                "solution_sens_qp_t_lam_min": 1e-10,
            })
            seed = np.ones(u_dim)  # 设置种子用于灵敏度计算
        else:
            seed = None
            
        # 使用batch模式当批次大小大于1且不需要灵敏度
        # use_batch = batch_size > 1 and not is_training
        use_batch = True
        num_threads = min(batch_size, multiprocessing.cpu_count()) * 2 if use_batch else 1
        # print("num threads is: ", num_threads)
        
        # try:
        start_time = time.time()
        # 调用solve_using_acados求解MPC问题，开启求解器重
        # print("solving with acados...")
        x_sol, u_sol, timing, sensitivities = solve_using_acados(
            problem,
            x0_np,
            Q_q_np,
            seed=seed,
            batched=use_batch,
            num_threads=num_threads,
            solver_options=solver_options,
            verify_kkt_residuals=False,
            vebose_solver_creation=True,
            # reuse_solver=True if not is_training else False # 开启求解器重用
            reuse_solver=True,  # 开启求解器重用
            code_export_suffix=code_export_suffix,
        )
        # print("time is:", timing)
        # print("total time used of solving with acados:", time.time() - start_time)
        # 将结果转换为PyTorch张量
        x_pred = torch.tensor(x_sol, dtype=torch.float32, device=x0.device)
        u_pred = torch.tensor(u_sol, dtype=torch.float32, device=x0.device)
        # print("u_pred is: ", u_pred)
        # print("x_pred is: ", x_pred)
        
        # 提取第一个控制作为最优控制
        opt_u = u_pred[0]
        
        # 保存上下文以便在backward中使用
        # Convert sensitivities from numpy to torch tensor if needed
        if sensitivities is not None and isinstance(sensitivities, np.ndarray):
            sensitivities = torch.tensor(sensitivities, dtype=torch.float32, device=x0.device)
        ctx.sensitivities = sensitivities
        ctx.s_dim = s_dim
        ctx.u_dim = u_dim
        ctx.batch_size = batch_size
        # ctx.save_for_backward(Q_diag, R_diag,)
        # print("total time used of solving with acados:", time.time() - total_start_time)
        # 返回结果
        return opt_u, x_pred
            
        # except Exception as e:
        #     raise RuntimeError(f"MPC solver error: {e}")
        #     # 如果求解失败，返回默认控制（重力平衡）
        #     default_u = torch.tensor([gz, 0.0, 0.0, 0.0], dtype=torch.float32).repeat(batch_size, 1)
        #     default_x = x0.unsqueeze(0).repeat(N_horizon+1, 1, 1)
        #     return default_u, default_x
    
    @staticmethod
    def backward(ctx, grad_u, grad_x):
        """
        反向传播：计算MPC参数的梯度
        
        Args:
            ctx: 保存的上下文
            grad_u: 最优控制的梯度 [batch_size, u_dim]
            grad_x: 预测轨迹的梯度 [horizon+1, batch_size, s_dim] (currently unused)
            
        Returns:
            各输入参数的梯度
        """

        # assert hasattr(ctx, 'saved_tensors') and len(ctx.saved_tensors) != 0
        # print("------------------------begin backward-----------------")
        # 从上下文中恢复数据
        # Q_diag_param, R_diag_param = ctx.saved_tensors
        sensitivities = ctx.sensitivities
        s_dim = ctx.s_dim
        u_dim = ctx.u_dim
        batch_size = ctx.batch_size
        
        # 初始化梯度
        # grad_x0 will be zero as we don't have sensitivities w.r.t. x0 from this setup
        grad_x0 = torch.zeros(batch_size, s_dim, device=grad_u.device)
        

        assert sensitivities is not None, "Sensitivities must not be None"

        grad_Q_q = torch.einsum("bkj,bk->bj", sensitivities, grad_u)

        # print("grad_Q is: ", grad_Q)
        # print("grad_R is: ", grad_R)
        # print("grad_u is: ", grad_u)
        # print("grad_u shape:", grad_u.shape)
        # print("grad_Q_q is:", grad_Q_q)
        # print("grad_Q_q shape is:", grad_Q_q.shape)
        # print("grad_x0 shape is:", grad_x0.shape)
        # print("grad_Q_q shape is:", grad_Q_q.shape)

        return (grad_x0, grad_Q_q) + (None,) * 13
class MpcModule(nn.Module):


    def __init__(self, T, dt, mpc_x_dim, action_dim, num_gates=1, solver_type="flatmpc", device="cpu", gz=9.81, mass=0.716, codegen_suffix: Optional[str]=None, use_spd_weights: bool = True):
        """
        初始化MPC模块，支持基于高阶决策变量的Policy Search for MPC
        
        Args:
            T: 预测时域长度
            dt: 时间步长
            mpc_x_dim: MPC状态维度（通常为10，四旋翼状态）
            action_dim: 控制动作维度（通常为4：thrust, wx, wy, wz）
            num_gates: 门的数量
            device: 计算设备
            gz: 重力加速度
            mass: 质量
        """
        super(MpcModule, self).__init__()
        self.device = torch.device(device)
        self.solver_type = solver_type.lower()
        if self.solver_type != "flatmpc":
            raise ValueError(
                f"Only flatmpc is supported in this slimmed project, got: {solver_type}"
            )
        
        # 状态和控制维度
        self.quad_s0_dim = 10  # (px, py, pz, qw, qx, qy, qz, vx, vy, vz)
        self.s_dim = mpc_x_dim
        self.u_dim = action_dim
        self.codegen_suffix = codegen_suffix
        self.num_gates = num_gates

        # 时间常数
        self.T = T
        self.dt = dt
        self.N = int(self.T/self.dt)

        # 物理参数
        self.gz = gz
        self.mass = mass

        # 四旋翼约束
        self.w_max_yaw = 6
        self.w_max_xy = 10
        # self.thrust_min = 2.0
        # self.thrust_max = 20.0

        # crazyfile
        self.thrust_min = 0.0
        self.thrust_max = 0.4723515

        
        self.flat_solver = FlatnessMPCSolver(
            H=self.N,
            dt=self.dt,
            mass=self.mass,
            g=self.gz,
            device=self.device,
            thrust_min=self.thrust_min,
            thrust_max=self.thrust_max,
            w_max_xy=self.w_max_xy,
            w_max_yaw=self.w_max_yaw,
            use_spd_weights=use_spd_weights,
        )
    
    def clear_solver_cache(self):
        """No-op for flatmpc-only implementation."""
        return

    def _create_casadi_model(self):
        """创建CasADi模型并通过RK4预离散化"""
        # 创建状态和控制变量
        self.ca_x = ca.SX.sym('x', self.s_dim)
        self.ca_u = ca.SX.sym('u', self.u_dim)
        
        # 提取状态分量
        px, py, pz = self.ca_x[0], self.ca_x[1], self.ca_x[2]
        qw, qx, qy, qz = self.ca_x[3], self.ca_x[4], self.ca_x[5], self.ca_x[6]
        vx, vy, vz = self.ca_x[7], self.ca_x[8], self.ca_x[9]
        
        # 提取控制分量
        thrust, wx, wy, wz = self.ca_u[0] / self.mass, self.ca_u[1], self.ca_u[2], self.ca_u[3]
        
        # 四元数导数
        quat_derivs_qw = -0.5 * (wx * qx + wy * qy + wz * qz)
        quat_derivs_qx = 0.5 * (wx * qw + wz * qy - wy * qz)
        quat_derivs_qy = 0.5 * (wy * qw - wz * qx + wx * qz)
        quat_derivs_qz = 0.5 * (wz * qw + wy * qx - wx * qy)
        
        # 速度导数
        vel_derivs_x = 2 * (qw * qy + qx * qz) * thrust
        vel_derivs_y = 2 * (qy * qz - qw * qx) * thrust
        vel_derivs_z = (qw**2 - qx**2 - qy**2 + qz**2) * thrust - self.gz
        
        # 位置导数 = 速度
        pos_derivs_x = vx
        pos_derivs_y = vy
        pos_derivs_z = vz
        
        # 定义连续时间动力学方程
        f_expl = ca.vertcat(
            pos_derivs_x, pos_derivs_y, pos_derivs_z,
            quat_derivs_qw, quat_derivs_qx, quat_derivs_qy, quat_derivs_qz,
            vel_derivs_x, vel_derivs_y, vel_derivs_z
        )
        
        # 保存连续时间动力学表达式（用于兼容性）
        self.ca_dynamics_expr = f_expl
        
        # 使用RK4方法离散化动力学
        # 创建ODE函数
        ode = ca.Function('ode', [self.ca_x[0:self.quad_s0_dim], self.ca_u], [f_expl])
        
        # 应用RK4积分
        dt = self.dt
        k1 = ode(self.ca_x[0:self.quad_s0_dim], self.ca_u)
        k2 = ode(self.ca_x[0:self.quad_s0_dim] + dt/2 * k1, self.ca_u)
        k3 = ode(self.ca_x[0:self.quad_s0_dim] + dt/2 * k2, self.ca_u)
        k4 = ode(self.ca_x[0:self.quad_s0_dim] + dt * k3, self.ca_u)
        
        # 计算RK4离散状态更新
        x_next = self.ca_x[0:self.quad_s0_dim] + dt/6 * (k1 + 2*k2 + 2*k3 + k4)
        
        # 四元数归一化（CasADi符号版本）
        quat_next = x_next[3:7]
        quat_norm = ca.sqrt(quat_next[0]**2 + quat_next[1]**2 + quat_next[2]**2 + quat_next[3]**2 + 1e-12)
        quat_normalized = quat_next / quat_norm
        
        # 构建归一化后的下一个状态
        self.ca_x_next = ca.vertcat(
            x_next[0:3],
            quat_normalized,
            x_next[7:10],
            self.ca_x[self.quad_s0_dim:]
        )
        
        # 保存离散时间动力学模型，用于ACADOS
        self.ca_discrete_dynamics = self.ca_x_next


    def _init_quad_dynamics(self):
        """初始化四旋翼动力学"""
        self.quad_dynamics = QuadrotorDynamics(self.gz, dt=self.dt).to(self.device)
    
    def forward(self, z, quad_s0, obs_full=None, is_training=False, spd_params=None):
        """
        基于高阶决策变量的MPC前向传播（完整acados实现）
        
        方案一扩展：支持SPD流形权重
        
        Args:
            z: 高阶决策变量 [batch_size, z_dim]，包含：
               - 目标位置权重、速度权重、控制权重等（对角线形式）
            quad_s0: 四旋翼当前状态 [batch_size, s_dim]
            obs_full: 完整64维观测向量 [batch_size, 64] - 用于目标函数计算
            is_training: 是否计算灵敏度，用于训练
            spd_params: SPD权重参数（方案一），包含完整的SPD Q矩阵
            
        Returns:
            opt_u: 最优控制动作 [batch_size, u_dim]
            x_pred: 预测轨迹 [N+1, batch_size, s_dim]
        """
        batch_size = quad_s0.shape[0]
        z_dim = z.shape[1]
        
        # 解析高阶决策变量z，生成MPC代价函数参数
        parsed_result = self._parse_decision_variables(z, quad_s0, obs_full, spd_params=spd_params)
        
        # 方案一：处理可能返回的元组（Q_q_batch, spd_params）
        if isinstance(parsed_result, tuple):
            Q_q_batch, spd_params_parsed = parsed_result
        else:
            Q_q_batch = parsed_result
            spd_params_parsed = None

        # print("Q_q_batch is in mpcmodule forward: ", Q_q_batch.shape)
        
        if self.flat_solver is None:
            raise RuntimeError("Flatness solver is not initialized")

        # Extract trajectories if available
        gate_traj = None
        formation_traj = None

        if isinstance(obs_full, TensorDict) or isinstance(obs_full, dict):
            if "gate_future_pos" in obs_full.keys():
                # [B, 1, H*9] or [B, H*9] -> [B, H, 9]
                gate_traj = obs_full["gate_future_pos"]
                if gate_traj.dim() == 3 and gate_traj.shape[1] == 1:
                    gate_traj = gate_traj.squeeze(1)
                if gate_traj.dim() == 2:
                    gate_traj = gate_traj.reshape(gate_traj.shape[0], -1, 9)
            else:
                raise ValueError("obs_full must contain 'gate_future_pos' for Flatness MPC")
            if "formation_future_pos" in obs_full.keys():
                # [B, 1, H*9] or [B, H*9] -> [B, H, 9]
                formation_traj = obs_full["formation_future_pos"]
                if formation_traj.dim() == 3 and formation_traj.shape[1] == 1:
                    formation_traj = formation_traj.squeeze(1)
                if formation_traj.dim() == 2:
                    formation_traj = formation_traj.reshape(formation_traj.shape[0], -1, 9)
            else:
                raise ValueError("obs_full must contain 'formation_future_pos' for Flatness MPC")
        opt_u, x_pred = self.flat_solver.solve(
            quad_s0,
            Q_q_batch,
            gate_traj=gate_traj,
            formation_traj=formation_traj,
            spd_params=spd_params_parsed,
        )
        # opt_u[...,1:] = 0.0  # 仅保留推力，其他角速度设为0
        # print("-------------------------1111------------------------")
        # print("agent id:", self.codegen_suffix)
        # print("quad_s0 is in mpcmodule forward: ", quad_s0)
        # print("z is in mpcmodule forward: ", z)
        # print("Q_q_batch is in mpcmodule forward: ", Q_q_batch)
        # print("opt_u is in mpcmodule forward: ", opt_u)
        # print("-------------------------2222------------------------")
        # print("x_pred is in mpcmodule forward: ", x_pred)
        
        return opt_u, x_pred
    
    def _parse_decision_variables(self, z, quad_s0, obs_full=None, spd_params=None):
        """
        解析门通过高阶决策变量，生成基于论文Policy Search for MPC的代价函数参数
        
        方案一扩展：支持SPD流形权重
        
        论文目标函数是纯距离成本，不需要传统的状态二次权重Q矩阵！
        
        Args:
            z: 门通过决策变量 [batch_size, z_dim]
               包含: [gate_follow_weight, formation_weight, endpoint_weight, control_weights]
            quad_s0: 当前单机状态 [batch_size, s_dim] - 仅用于提取位置
            obs_full: 完整64维观测向量 [batch_size, 64] - 用于目标函数计算
            spd_params: SPD权重参数（方案一），包含完整的SPD Q矩阵
            
        Returns:
            cost_params: 批量代价参数，包含门通过距离成本函数的所有参数
        """
        batch_size = z.shape[0]

        # === 特殊处理：Flatness MPC 支持 33 维全参数输入 (Jerk Model) ===
        if self.solver_type == "flatmpc" and z.shape[1] == 30:
            # 直接返回 z，因为 diff_flatness 已经更新为处理 33 维输入
            goal_position = self._estimate_endpoint_target(obs_full)  # [batch_size, 3]
            
            # 方案一：如果提供了SPD参数，传递给FlatnessSolver
            if spd_params is not None:
                # 将SPD参数编码到返回值中（用于后续处理）
                return torch.cat([z, goal_position], dim=1), spd_params
            
            return torch.cat([z, goal_position], dim=1)  # [batch_size, 30 + 3]
        
        # print("z shape is:", z.shape)
        # print("solver_type is:", self.solver_type)
        # 解析门通过决策变量（基于论文公式 + 编队成本）
        # z = [gate_follow_weight, formation_weight, endpoint_weight, control_weights]
        gate_follow_weight = z[:, 0:1]    # γ_i: 门跟随权重
        formation_weight = z[:, 1:2]      # β_formation: 编队保持权重（新增）
        endpoint_weight = z[:, 2:3]       # 终点到达权重
        control_weights = z[:, 3:4]       # 控制权重（用于动作正则化）
        
        # 只需要7个门通过参数，不再需要额外的R权重
        expected_z_dim = 4  # [gate_follow_weight, formation_weight, endpoint_weight, control_weights]
        
        # 严格检查决策变量维度
        if z.shape[1] != expected_z_dim:
            raise ValueError(f"决策变量维度错误: 期望{expected_z_dim}维，实际{z.shape[1]}维。"
                           f"应包含: gate_params(4) = [gate_follow_weight, formation_weight, endpoint_weight, control_weights]")
        
        # 控制权重处理 - 直接使用control_weights参数作为所有控制维度的权重
        R_diag = control_weights.expand(-1, self.u_dim)  # 扩展到[batch_size, u_dim]，所有4个控制维度使用相同权重
        
        # 验证必须传递完整观测用于目标函数计算
        if obs_full is None:
            raise ValueError("必须传递obs_full参数（64维完整观测）用于MPC目标函数计算。"
                           f"接收到的obs_full: {obs_full}")
        
        
        # 构造基于论文的门通过距离成本函数
        distance_cost_params = self._construct_paper_distance_costs(
            gate_follow_weight, formation_weight, endpoint_weight, obs_full
        )
        
        # 组合所有代价参数：控制权重 + 距离成本参数
        # cost_params 结构: [R_diag(u_dim), distance_cost_params(variable)]
        # 注意：acados现在期望16维参数而非传统的28维权重矩阵
        cost_params = torch.cat([R_diag, distance_cost_params], dim=1)
        
        # 验证参数维度（应该是4+12+9+3=28维）
        expected_dim = self.u_dim + (3+3+3+1+1+1) + 3 + 3 + 3 + 3 # 4 + 12 + 9 + 3 = 28
        if cost_params.shape[1] != expected_dim:
            raise ValueError(f"Cost params dimension mismatch: expected {expected_dim}, got {cost_params.shape[1]}")
        
        return cost_params
    
    def _construct_paper_distance_costs(self, gate_follow_weight, formation_weight, endpoint_weight, obs_input):
        """
        构造严格按照论文的距离成本函数参数
        
        论文目标函数全部基于距离 + 新增编队成本：
        1. Gate-Pass: ||position - gate_center||² at time t_i
        2. Gate-Follow: ||position - gate_center||² with Gaussian time weights
        3. Formation: ||position - formation_target||² throughout trajectory (新增)
        4. Terminal: ||final_position - goal||²
        5. Action Regularization: ||u - u_ref||²
        
        Args:
            gate_follow_weight: 门跟随权重 γ_i [batch_size, 1]
            formation_weight: 编队权重 [batch_size, 1]
            endpoint_weight: 终点权重 [batch_size, 1]
            obs_input: 完整64维观测 [batch_size, 64]
            
        Returns:
            distance_params: 距离成本函数参数 [batch_size, param_dim]
        """
        batch_size = obs_input.shape[0]
        device = obs_input.device
        
        # 从观测中提取目标位置
        gate_center = self._estimate_gate_position(obs_input)          # [batch_size, 3] 门中心
        goal_position = self._estimate_endpoint_target(obs_input)      # [batch_size, 3] 终点目标
        formation_target_position = self._estimate_formation_target(obs_input)  # [batch_size, 3] 编队目标
        
        # === 新增：提取动力学预测所需的额外参数 ===
        gate_velocity = self._estimate_gate_velocity(obs_input)        # [batch_size, 3] 门线速度
        gate_ang_vel = self._estimate_gate_angular_velocity(obs_input) # [batch_size, 3] 门角速度
        
        # === 关键修改：计算编队真实平均速度 ===
        formation_velocity = self._estimate_formation_velocity(obs_input) # [batch_size, 3]
        
        # 估算门的摆动支点 (Pivot Point)
        # 基于环境配置：Pivot X = Gate X, Pivot Y = 0, Pivot Z = 1.0 + Length(2.0) = 3.0
        # 注意：这里假设所有环境的门参数一致，且坐标系已去除了环境偏移
        gate_pivot = gate_center.clone()
        gate_pivot[:, 1] = 0.0  # Y轴中心
        gate_pivot[:, 2] = 3.0  # Z轴高度 (1.0m base + 2.0m arm)
        
        # 组装距离成本参数 - 权重不需要expand，每个stage使用相同的标量权重
        distance_params = torch.cat([
            gate_center,                                          # [batch_size, 3] 门中心位置
            goal_position,                                        # [batch_size, 3] 目标位置
            formation_target_position,                            # [batch_size, 3] 编队目标位置
            gate_follow_weight,                                   # [batch_size, 1] Gate-Follow权重 (标量)
            formation_weight,                                     # [batch_size, 1] Formation权重 (标量)
            endpoint_weight,                                      # [batch_size, 1] 终端权重
            gate_velocity,                                        # [batch_size, 3] 门线速度 (新增)
            gate_ang_vel,                                         # [batch_size, 3] 门角速度 (新增)
            gate_pivot,                                           # [batch_size, 3] 门支点 (新增)
            formation_velocity,                                   # [batch_size, 3] 编队速度 (新增)
        ], dim=1)
        
        return distance_params

    def _estimate_formation_velocity(self, obs_input):
        """
        计算编队的真实平均速度 (Self + Others)
        这对于对齐RL中的Laplacian编队奖励至关重要
        """
        if isinstance(obs_input, (dict, TensorDict)):
            if ("agents", "observation") in obs_input.keys(True):
                obs_input = obs_input[("agents", "observation")]
            
            # 1. 获取自身速度
            # obs_self: [batch, 1, 13] -> vel is at [3:6]
            obs_self = obs_input["obs_self"]
            vel_self = obs_self[..., 0, 3:6] # [batch, 3]
            
            # 2. 获取队友速度
            # obs_others: [batch, N-1, 13] -> vel is at [3:6]
            obs_others = obs_input["obs_others"]
            vel_others = obs_others[..., 3:6] # [batch, N-1, 3]
            
            # 3. 计算平均速度 (Centroid Velocity)
            # sum(others) + self
            sum_vel = vel_others.sum(dim=1) + vel_self
            n_drones = vel_others.shape[1] + 1
            avg_vel = sum_vel / n_drones
            
            return avg_vel
            
        return torch.zeros(obs_input.shape[0], 3, device=obs_input.device)

    
    def _estimate_gate_position(self, obs_input):
        """
        从观测输入中提取门位置信息
        
        Args:
            obs_input: 64维完整观测 [batch_size, 64] 或 TensorDict [B, N, A, ...]
            
        Returns:
            gate_center: 门中心位置 [batch_size, 3]
        """
        if isinstance(obs_input, (dict, TensorDict)):
            # 处理嵌套的TensorDict: {"agents": {"observation": {...}}}
            if ("agents", "observation") in obs_input.keys(True):
                obs_input = obs_input[("agents", "observation")]
            
            # gate_info: [B, (N, A,) extra..., 18] 包含 corners(12), vel(3), ang_vel(3)
            gate_info = obs_input["gate_info"]
            # 完全展平除了第一个batch维度
            gate_info = gate_info.reshape(gate_info.shape[0], -1)
            # 提取前12维作为corners
            gate_corners = gate_info[:, :12].reshape(gate_info.shape[0], 4, 3)
            gate_center = torch.mean(gate_corners, dim=1)  # [batch_size, 3]
            return gate_center

        # 使用集中化的观测提取器
        return observation_extractor.get_gate_center(obs_input)
    
    def _estimate_formation_target(self, obs_input):
        """
        从观测输入中提取编队目标信息
        
        Args:
            obs_input: 64维完整观测 [batch_size, 64] 或 TensorDict [B, N, A, ...]
        
        Returns:
            formation_target_position: 理想编队位置 [batch_size, 3]
        """
        if isinstance(obs_input, (dict, TensorDict)):
            # 处理嵌套的TensorDict
            if ("agents", "observation") in obs_input.keys(True):
                obs_input = obs_input[("agents", "observation")]
            
            formation_target = obs_input["formation_target"]
            # 完全展平除了第一个batch维度
            formation_target = formation_target.reshape(formation_target.shape[0], -1)
            # 提取前3维作为位置
            return formation_target[:, :3]

        # 使用集中化的观测提取器
        return observation_extractor.get_formation_target_position(obs_input)
    
    def _estimate_endpoint_target(self, obs_input):
        """
        从观测输入中提取终点目标信息
        
        Args:
            obs_input: 64维完整观测 [batch_size, 64] 或 TensorDict [B, N, A, ...]
            
        Returns:
            endpoint_target: 绝对终点位置 [batch_size, 3]
        """
        if isinstance(obs_input, (dict, TensorDict)):
            # 处理嵌套的TensorDict
            if ("agents", "observation") in obs_input.keys(True):
                obs_input = obs_input[("agents", "observation")]
            
            # endpoint_info: [B, (N, A,) extra..., 3] 包含 pos(3)
            endpoint_info = obs_input["endpoint_info"]
            # 完全展平除了第一个batch维度
            endpoint_info = endpoint_info.reshape(endpoint_info.shape[0], -1)
            # 提取前3维作为位置
            return endpoint_info[:, :3]

        # 使用集中化的观测提取器
        return observation_extractor.get_endpoint_target_position(obs_input)

    def _estimate_gate_velocity(self, obs_input):
        """从观测中提取门线速度"""
        if isinstance(obs_input, (dict, TensorDict)):
            if ("agents", "observation") in obs_input.keys(True):
                obs_input = obs_input[("agents", "observation")]
            # gate_info: [..., 18], vel is at index 12-15
            gate_info = obs_input["gate_info"]
            gate_info = gate_info.reshape(gate_info.shape[0], -1)
            return gate_info[:, 12:15]
        return torch.zeros(obs_input.shape[0], 3, device=obs_input.device)

    def _estimate_gate_angular_velocity(self, obs_input):
        """从观测中提取门角速度"""
        if isinstance(obs_input, (dict, TensorDict)):
            if ("agents", "observation") in obs_input.keys(True):
                obs_input = obs_input[("agents", "observation")]
            # gate_info: [..., 18], ang_vel is at index 15-18
            gate_info = obs_input["gate_info"]
            gate_info = gate_info.reshape(gate_info.shape[0], -1)
            return gate_info[:, 15:18]
        return torch.zeros(obs_input.shape[0], 3, device=obs_input.device)
    
    def _construct_paper_cost_matrices(self, gate_params, batch_size):
        """
        根据论文公式构造精确的成本矩阵
        
        按照论文"Policy Search for Model Predictive Control"构造：
        - Q_p: Gate-Pass 成本矩阵 (位置权重)
        - Q_f: Gate-Follow 成本矩阵 (位置权重)
        - Q_goal: 终端成本矩阵
        - Q_u: 控制正则化矩阵
        
        Args:
            gate_params: 门通过参数 [batch_size, param_dim]
            batch_size: 批次大小
            
        Returns:
            cost_matrices: 包含所有成本矩阵的字典
        """
        device = gate_params.device
        
        # 解析参数
        param_start = 0
        gate_center = gate_params[:, param_start:param_start+3]  # [batch_size, 3]
        param_start += 3
        goal_position = gate_params[:, param_start:param_start+3]  # [batch_size, 3] 
        param_start += 3
        time_index = gate_params[:, param_start:param_start+1]  # [batch_size, 1]
        param_start += 1
        gate_pass_weights = gate_params[:, param_start:param_start+self.N]  # [batch_size, N]
        param_start += self.N
        gate_follow_weights = gate_params[:, param_start:param_start+self.N]  # [batch_size, N]
        param_start += self.N
        terminal_weight = gate_params[:, param_start:param_start+1]  # [batch_size, 1]
        param_start += 1
        Q_p_weight = gate_params[:, param_start:param_start+1]  # [batch_size, 1]
        param_start += 1
        Q_f_weight = gate_params[:, param_start:param_start+1]  # [batch_size, 1]
        
        return {
            'gate_center': gate_center,
            'goal_position': goal_position,
            'time_index': time_index,
            'gate_pass_weights': gate_pass_weights,
            'gate_follow_weights': gate_follow_weights,
            'terminal_weight': terminal_weight,
            'Q_p_weight': Q_p_weight,
            'Q_f_weight': Q_f_weight
        }


# 导出API，保持与原始MPC类兼容
class MPC(nn.Module):
    """
    Nonlinear MPC using acados for quadrotor control
    
    支持方案一：SPD流形权重学习
    """
    def __init__(self, T, dt, mpc_x_dim, action_dim, num_gates=1, solver_type="flatmpc", device="cpu", codegen_suffix: Optional[str]=None, use_spd_weights: bool = True):
        """
        Nonlinear MPC for quadrotor control with Policy Search for MPC
        
        Args:
            use_spd_weights: 是否使用SPD流形权重（方案一）
        """
        super(MPC, self).__init__()
        # device = "cpu"
        self.codegen_suffix = codegen_suffix
        self.use_spd_weights = use_spd_weights
        self.mpc_module = MpcModule(
            T,
            dt,
            mpc_x_dim,
            action_dim,
            num_gates,
            solver_type,
            device,
            mass=0.028,
            codegen_suffix=codegen_suffix,
            use_spd_weights=use_spd_weights,
        )
        

        import shutil
        suffix = f"_{codegen_suffix}" if codegen_suffix else ""
        shutil.rmtree(f"need_sense_c_generated_code{suffix}", ignore_errors=True)
        shutil.rmtree(f"no_need_sense_c_generated_code{suffix}", ignore_errors=True)
        # Legacy directory cleanup for backwards compatibility
        if not codegen_suffix:
            shutil.rmtree("c_generated_code", ignore_errors=True)
        # os.remove("acados_ocp_nlp_no_sens.json")
        # os.remove("acados_ocp_nlp_sens.json",)
        # os.remove("acados_ocp_nlp.json")

    def solve(self, z, quad_s0, obs_full=None, is_training=False, spd_params=None):
        """
        求解基于高阶决策变量的MPC问题
        
        Args:
            z: 高阶决策变量，shape为[batch_size, z_dim]
            quad_s0: 四旋翼当前状态 [batch_size, s_dim]
            obs_full: 完整64维观测向量 [batch_size, 64] - 用于目标函数计算
            is_training: 是否计算灵敏度，用于训练
            spd_params: SPD权重参数（方案一）
                
        Returns:
            opt_u: 最优控制动作 [batch_size, u_dim]
            x_pred: 预测轨迹 [batch_size, N+1, s_dim]
        """
        return self.mpc_module(z, quad_s0, obs_full, is_training, spd_params=spd_params)
    
    def forward(self, z, quad_s0, obs_full=None, is_training=False, spd_params=None):
        """
        与solve相同，用于PyTorch模块兼容
        
        Args:
            spd_params: SPD权重参数（方案一），包含完整的SPD Q矩阵
        """
        return self.solve(z, quad_s0, obs_full, is_training, spd_params=spd_params)

class QuadrotorDynamics(nn.Module):
    """
    四旋翼动力学模型
    实现基于四元数的四旋翼动力学，适用于MPC优化
    """
    
    def __init__(self, gz=9.81, dt=0.05):
        """
        初始化四旋翼动力学模型
        
        Args:
            gz: 重力加速度
            dt: 时间步长
        """
        super().__init__()
        self.register_buffer("gz", torch.tensor(gz, dtype=torch.float32))
        self.register_buffer("dt", torch.tensor(dt, dtype=torch.float32))

    def forward(self, x, u):
        """
        执行四旋翼动力学的前向传播
        
        Args:
            x: 当前状态
            u: 控制输入
        
        Returns:
            x_next: 下一个状态
        """
        # 确保输入张量至少是二维的
        x_orig_shape = x.shape
        u_orig_shape = u.shape
        
        if x.dim() == 1:
            x = x.unsqueeze(0)  # 添加批次维度
        if u.dim() == 1:
            u = u.unsqueeze(0)  # 添加批次维度
            
        # RK4 积分
        k1 = self.state_derivatives(x, u, self.gz)
        k2 = self.state_derivatives(x + 0.5 * self.dt * k1, u, self.gz)
        k3 = self.state_derivatives(x + 0.5 * self.dt * k2, u, self.gz)
        k4 = self.state_derivatives(x + self.dt * k3, u, self.gz)
        
        # 使用可微分操作更新状态
        x_next_unnorm = x + (self.dt / 6.0) * (k1 + 2*k2 + 2*k3 + k4)
        
        # 四元数归一化
        quat = x_next_unnorm[:, 3:7]
        quat_norm = torch.sqrt(torch.sum(quat**2, dim=1, keepdim=True) + 1e-12)
        quat_normalized = quat / quat_norm
        
        # 构建最终状态向量
        x_next = torch.cat([
            x_next_unnorm[:, :3],
            quat_normalized,
            x_next_unnorm[:, 7:10]
        ], dim=1)
        
        # 恢复原始形状（如果需要）
        if len(x_orig_shape) == 1:
            x_next = x_next.squeeze(0)
        
        return x_next

    # @torch.jit.script
    @staticmethod
    def state_derivatives(x_state, u_state, gz):
        """
        计算状态导数
        
        Args:
            x_state: 当前状态
            u_state: 控制输入
            gz: 重力加速度
            
        Returns:
            状态导数
        """
        # 确保输入张量至少是二维的
        x_orig_shape = x_state.shape

        if x_state.dim() == 1:
            x_state = x_state.unsqueeze(0)
        if u_state.dim() == 1:
            u_state = u_state.unsqueeze(0)

        pos_derivs = x_state[:, 7:10]
        quat = x_state[:, 3:7]

        if u_state.size(1) < 4:
            pad_width = 4 - u_state.size(1)
            padding = torch.zeros(u_state.size(0), pad_width, device=u_state.device, dtype=u_state.dtype)
            u_padded = torch.cat([u_state, padding], dim=1)
        else:
            u_padded = u_state

        thrust_s = u_padded[:, 0:1]
        wx_s = u_padded[:, 1:2]
        wy_s = u_padded[:, 2:3]
        wz_s = u_padded[:, 3:4]

        qw_s = quat[:, 0:1]
        qx_s = quat[:, 1:2]
        qy_s = quat[:, 2:3]
        qz_s = quat[:, 3:4]
        
        # 计算四元数导数
        quat_derivs_qw = -wx_s * qx_s - wy_s * qy_s - wz_s * qz_s
        quat_derivs_qx = wx_s * qw_s + wz_s * qy_s - wy_s * qz_s
        quat_derivs_qy = wy_s * qw_s - wz_s * qx_s + wx_s * qz_s
        quat_derivs_qz = wz_s * qw_s + wy_s * qx_s - wx_s * qy_s
        
        quat_derivs = torch.cat([
            quat_derivs_qw, quat_derivs_qx, quat_derivs_qy, quat_derivs_qz
        ], dim=1) * 0.5
        
        # 计算速度导数
        gravity = gz.to(device=u_padded.device, dtype=u_padded.dtype)
        vel_derivs_x = 2 * (qw_s * qy_s + qx_s * qz_s) * thrust_s
        vel_derivs_y = 2 * (qy_s * qz_s - qw_s * qx_s) * thrust_s
        vel_derivs_z = (qw_s.square() - qx_s.square() - qy_s.square() + qz_s.square()) * thrust_s - gravity
        
        vel_derivs = torch.cat([vel_derivs_x, vel_derivs_y, vel_derivs_z], dim=1)
        
        # 合并所有导数
        derivs = torch.cat([pos_derivs, quat_derivs, vel_derivs], dim=1)
        
        # 恢复原始形状（如果需要）
        if len(x_orig_shape) == 1:
            derivs = derivs.squeeze(0)
            
        return derivs
    
    def grad_input(self, x, u):
        """
        计算动力学相对于输入的雅可比矩阵 (Jacobian)，使用完全向量化的计算
        
        Args:
            x: 当前状态 [batch_size, n_state]
            u: 控制输入 [batch_size, n_ctrl]
            
        Returns:
            R: 状态对状态的雅可比矩阵 [batch_size, n_state, n_state]
            S: 状态对控制的雅可比矩阵 [batch_size, n_state, n_ctrl]
        """
        # 确保输入张量至少是二维的
        if x.dim() == 1:
            x = x.unsqueeze(0)  # 添加批次维度
        if u.dim() == 1:
            u = u.unsqueeze(0)  # 添加批次维度
        
        batch_size = x.size(0)
        n_state = 10  # 状态维度: (px, py, pz, qw, qx, qy, qz, vx, vy, vz)
        n_ctrl = 4    # 控制维度: (c_thrust, wx, wy, wz)
        
        # 初始化雅可比矩阵
        R = torch.zeros(batch_size, n_state, n_state, device=x.device)
        S = torch.zeros(batch_size, n_state, n_ctrl, device=x.device)
        
        # 从状态中提取各个部分
        pos = x[:, :3]  # 位置: px, py, pz
        quat = x[:, 3:7]  # 四元数: qw, qx, qy, qz
        vel = x[:, 7:10]  # 速度: vx, vy, vz
        
        # 分解四元数
        qw = quat[:, 0].unsqueeze(1)
        qx = quat[:, 1].unsqueeze(1)
        qy = quat[:, 2].unsqueeze(1)
        qz = quat[:, 3].unsqueeze(1)
        
        # 分解控制输入
        thrust = u[:, 0].unsqueeze(1)
        wx = u[:, 1].unsqueeze(1)
        wy = u[:, 2].unsqueeze(1)
        wz = u[:, 3].unsqueeze(1)
        
        # ------ 计算状态对状态的雅可比矩阵 R ------
        
        # 位置对速度的导数 (∂pos/∂vel) - RK4积分下的影响
        # 为每个批次创建一个单位矩阵，并按位置乘以dt
        for i in range(3):
            # 批量设置 ∂position_i/∂velocity_i = dt
            R[:, i, i+7] = self.dt
        
        # 四元数对四元数的导数 (∂quat/∂quat)
        # qw对四元数的导数
        R[:, 3, 3] = 1.0 - 0.5 * self.dt * (wx**2 + wy**2 + wz**2).squeeze(1)
        R[:, 3, 4] = -0.5 * self.dt * wx.squeeze(1)
        R[:, 3, 5] = -0.5 * self.dt * wy.squeeze(1)
        R[:, 3, 6] = -0.5 * self.dt * wz.squeeze(1)
        
        # qx对四元数的导数
        R[:, 4, 3] = 0.5 * self.dt * wx.squeeze(1)
        R[:, 4, 4] = 1.0 - 0.5 * self.dt * (wy**2 + wz**2).squeeze(1)
        R[:, 4, 5] = 0.5 * self.dt * wz.squeeze(1)
        R[:, 4, 6] = -0.5 * self.dt * wy.squeeze(1)
        
        # qy对四元数的导数
        R[:, 5, 3] = 0.5 * self.dt * wy.squeeze(1)
        R[:, 5, 4] = -0.5 * self.dt * wz.squeeze(1)
        R[:, 5, 5] = 1.0 - 0.5 * self.dt * (wx**2 + wz**2).squeeze(1)
        R[:, 5, 6] = 0.5 * self.dt * wx.squeeze(1)
        
        # qz对四元数的导数
        R[:, 6, 3] = 0.5 * self.dt * wz.squeeze(1)
        R[:, 6, 4] = 0.5 * self.dt * wy.squeeze(1)
        R[:, 6, 5] = -0.5 * self.dt * wx.squeeze(1)
        R[:, 6, 6] = 1.0 - 0.5 * self.dt * (wx**2 + wy**2).squeeze(1)
        
        # 速度对四元数的导数 (∂vel/∂quat) - 考虑推力变换
        # vx对四元数的导数
        R[:, 7, 3] = 2 * self.dt * qy.squeeze(1) * thrust.squeeze(1)
        R[:, 7, 4] = 2 * self.dt * qz.squeeze(1) * thrust.squeeze(1)
        R[:, 7, 5] = 2 * self.dt * qw.squeeze(1) * thrust.squeeze(1)
        R[:, 7, 6] = 2 * self.dt * qx.squeeze(1) * thrust.squeeze(1)
        
        # vy对四元数的导数
        R[:, 8, 3] = -2 * self.dt * qx.squeeze(1) * thrust.squeeze(1)
        R[:, 8, 4] = -2 * self.dt * qw.squeeze(1) * thrust.squeeze(1)
        R[:, 8, 5] = 2 * self.dt * qz.squeeze(1) * thrust.squeeze(1)
        R[:, 8, 6] = 2 * self.dt * qy.squeeze(1) * thrust.squeeze(1)
        
        # vz对四元数的导数
        R[:, 9, 3] = 2 * self.dt * qw.squeeze(1) * thrust.squeeze(1)
        R[:, 9, 4] = -2 * self.dt * qx.squeeze(1) * thrust.squeeze(1)
        R[:, 9, 5] = -2 * self.dt * qy.squeeze(1) * thrust.squeeze(1)
        R[:, 9, 6] = 2 * self.dt * qz.squeeze(1) * thrust.squeeze(1)
        
        # ------ 计算状态对控制的雅可比矩阵 S ------
        
        # 四元数对角速度的导数 (∂quat/∂w)
        # qw对角速度的导数
        S[:, 3, 1] = -0.5 * self.dt * qx.squeeze(1)
        S[:, 3, 2] = -0.5 * self.dt * qy.squeeze(1)
        S[:, 3, 3] = -0.5 * self.dt * qz.squeeze(1)
        
        # qx对角速度的导数
        S[:, 4, 1] = 0.5 * self.dt * qw.squeeze(1)
        S[:, 4, 2] = -0.5 * self.dt * qz.squeeze(1)
        S[:, 4, 3] = 0.5 * self.dt * qy.squeeze(1)
        
        # qy对角速度的导数
        S[:, 5, 1] = 0.5 * self.dt * qz.squeeze(1)
        S[:, 5, 2] = 0.5 * self.dt * qw.squeeze(1)
        S[:, 5, 3] = -0.5 * self.dt * qx.squeeze(1)
        
        # qz对角速度的导数
        S[:, 6, 1] = -0.5 * self.dt * qy.squeeze(1)
        S[:, 6, 2] = 0.5 * self.dt * qx.squeeze(1)
        S[:, 6, 3] = 0.5 * self.dt * qw.squeeze(1)
        
        # 速度对推力的导数 (∂vel/∂thrust)
        # vx对推力的导数
        S[:, 7, 0] = 2 * self.dt * (qw * qy + qx * qz).squeeze(1)
        
        # vy对推力的导数
        S[:, 8, 0] = 2 * self.dt * (qy * qz - qw * qx).squeeze(1)
        
        # vz对推力的导数
        S[:, 9, 0] = self.dt * (qw**2 - qx**2 - qy**2 + qz**2).squeeze(1)
        
        return R, S
