import torch
import torch.nn as nn
import numpy as np

class FlatnessMPCSolver(nn.Module):
    """
    基于微分平坦性的MPC求解器
    
    方案一扩展：支持SPD流形权重学习
    使用非对角Q矩阵表达状态间的耦合关系
    """
    def __init__(self, H=10, dt=0.016, mass=1.0, g=9.81, device='cpu',
                 thrust_min=0.0, thrust_max=20.0, w_max_xy=10.0, w_max_yaw=6.0,
                 use_spd_weights: bool = True):
        super().__init__()
        self.H = H          # 预测时域长度
        self.dt = dt        # 时间步长
        self.mass = mass
        self.g = g
        self.device = device
        self.use_spd_weights = use_spd_weights  # 方案一配置
        
        self.thrust_min = thrust_min
        self.thrust_max = thrust_max
        self.w_max_xy = w_max_xy
        self.w_max_yaw = w_max_yaw
        
        # === 1. 定义线性动力学 (三重积分器 / Jerk模型) ===
        # 状态 x = [px, py, pz, vx, vy, vz, ax, ay, az]^T (9维)
        # 控制 u = [jx, jy, jz]^T (3维)
        # x_{k+1} = A x_k + B u_k
        
        self.nx = 9
        self.nu = 3
        
        self.A = torch.eye(9, device=device)
        # p_{k+1} = p_k + v_k*dt + 0.5*a_k*dt^2
        self.A[0, 3] = dt; self.A[1, 4] = dt; self.A[2, 5] = dt
        self.A[0, 6] = 0.5*dt**2; self.A[1, 7] = 0.5*dt**2; self.A[2, 8] = 0.5*dt**2
        
        # v_{k+1} = v_k + a_k*dt
        self.A[3, 6] = dt; self.A[4, 7] = dt; self.A[5, 8] = dt
        
        self.B = torch.zeros(9, 3, device=device)
        # p_{k+1} += j_k * dt^3 / 6
        self.B[0, 0] = dt**3/6; self.B[1, 1] = dt**3/6; self.B[2, 2] = dt**3/6
        # v_{k+1} += j_k * dt^2 / 2
        self.B[3, 0] = dt**2/2; self.B[4, 1] = dt**2/2; self.B[5, 2] = dt**2/2
        # a_{k+1} += j_k * dt
        self.B[6, 0] = dt;      self.B[7, 1] = dt;      self.B[8, 2] = dt

    def solve(self, quad_s0, Q_q_batch, gate_traj, formation_traj, spd_params=None):
        """
        Adapter to match the interface of other solvers.
        
        方案一扩展：支持SPD流形权重
        
        Args:
            quad_s0: [B, 13] (px, py, pz, qw, qx, qy, qz, vx, vy, vz, ax, ay, az)
            Q_q_batch: [B, 33] - see Mpc.py for structure (Flatness mode with Jerk)
            gate_traj: [B, H, 9] Optional pre-computed gate trajectory (Pos + Vel + Acc)
            formation_traj: [B, H, 9] Optional pre-computed formation trajectory (Pos + Vel + Acc)
            spd_params: SPD权重参数（方案一），包含完整的3x3 SPD Q矩阵
        """
        batch_size = quad_s0.shape[0]

        # === 1. 解析参数 (基于新的 33 维输入) ===
        # Q_q_batch structure:
        # 0:3   -> Gate Pos weights
        # 3:6   -> Gate Vel weights
        # 6:9   -> Gate Acc weights (New)
        # 9:12  -> Formation Pos weights
        # 12:15 -> Formation Vel weights
        # 15:18 -> Formation Acc weights (New)
        # 18:21 -> Endpoint Pos weights
        # 21:24 -> Endpoint Vel weights
        # 24:27 -> Endpoint Acc weights (New)
        # 27:30 -> Control weights (R) (Jerk weights)
        # 30:33 -> Goal position (x, y, z)

        w_gate_pos = Q_q_batch[:, 0:3]
        w_gate_vel = Q_q_batch[:, 3:6]
        w_gate_acc = Q_q_batch[:, 6:9]
        
        w_form_pos = Q_q_batch[:, 9:12]
        w_form_vel = Q_q_batch[:, 12:15]
        w_form_acc = Q_q_batch[:, 15:18]
        
        w_end_pos  = Q_q_batch[:, 18:21]
        w_end_vel  = Q_q_batch[:, 21:24]
        w_end_acc  = Q_q_batch[:, 24:27]
        
        w_u        = Q_q_batch[:, 27:30]
        
        goal_position = Q_q_batch[:, 30:33] # [B, 3]

        # === 方案一：处理SPD权重 ===
        # 如果提供了SPD参数，使用完整的Q矩阵而不是对角线
        Q_pos_matrix = None
        Q_vel_matrix = None
        Q_acc_matrix = None
        
        if spd_params is not None and self.use_spd_weights:
            # 提取SPD Q矩阵
            # 合并各类权重的SPD矩阵
            Q_gate_pos = spd_params.get('Q_gate_pos')  # [B, 3, 3]
            Q_form_pos = spd_params.get('Q_form_pos')  # [B, 3, 3]
            Q_end_pos = spd_params.get('Q_end_pos')    # [B, 3, 3]
            
            Q_gate_vel = spd_params.get('Q_gate_vel')
            Q_form_vel = spd_params.get('Q_form_vel')
            Q_end_vel = spd_params.get('Q_end_vel')
            
            Q_gate_acc = spd_params.get('Q_gate_acc')
            Q_form_acc = spd_params.get('Q_form_acc')
            Q_end_acc = spd_params.get('Q_end_acc')
            
            # 聚合SPD矩阵（加权求和）
            if Q_gate_pos is not None:
                Q_pos_matrix = Q_gate_pos + Q_form_pos + Q_end_pos
                Q_vel_matrix = Q_gate_vel + Q_form_vel + Q_end_vel
                Q_acc_matrix = Q_gate_acc + Q_form_acc + Q_end_acc

        # === Extract Trajectories (Pos, Vel, Acc) ===
        # gate_traj: [B, H, 9]
        if gate_traj is not None and gate_traj.shape[-1] == 9:
            gate_pos_traj = gate_traj[..., 0:3]
            gate_vel_traj = gate_traj[..., 3:6]
            gate_acc_traj = gate_traj[..., 6:9]
        else:
            # Fallback or Error
            raise ValueError(f"gate_traj must be provided with shape [B, H, 9] (Pos + Vel + Acc), got {gate_traj.shape if gate_traj is not None else 'None'}")
            
        if formation_traj is not None and formation_traj.shape[-1] == 9:
            form_pos_traj = formation_traj[..., 0:3]
            form_vel_traj = formation_traj[..., 3:6]
            form_acc_traj = formation_traj[..., 6:9]
        else:
            raise ValueError(f"formation_traj must be provided with shape [B, H, 9] (Pos + Vel + Acc), got {formation_traj.shape if formation_traj is not None else 'None'}")

        # === Construct Time-Varying Reference ===
        x_ref_seq = [] 
        Q_seq = []     
        
        # Pre-calculate total weights
        w_total_pos = w_gate_pos + w_form_pos + w_end_pos # [B, 3]
        w_total_vel = w_gate_vel + w_form_vel + w_end_vel # [B, 3]
        w_total_acc = w_gate_acc + w_form_acc + w_end_acc # [B, 3]
        
        # Effective Q_pos/Q_vel/Q_acc is the sum of weights
        Q_diag = torch.cat([w_total_pos, w_total_vel, w_total_acc], dim=1) # [B, 9]
        
        for k in range(self.H):
            t = k * self.dt
            
            # A. Dynamic Formation Target
            form_target_k = form_pos_traj[:, k, :]
            form_vel_k = form_vel_traj[:, k, :]
            
            # B. Dynamic Gate Position
            gate_center_k = gate_pos_traj[:, k, :]
            gate_vel_k = gate_vel_traj[:, k, :]
            gate_acc_k = gate_acc_traj[:, k, :]
             
            
            # C. Combine Targets into Single Reference
            # Weighted average of targets
            # Add epsilon to avoid division by zero if all weights are zero
            denom_pos = w_total_pos + 1e-6
            denom_vel = w_total_vel + 1e-6
            denom_acc = w_total_acc + 1e-6
            
            p_weighted = (w_gate_pos * gate_center_k + 
                          w_form_pos * form_target_k + 
                          w_end_pos * goal_position) / denom_pos
            
            # Velocity reference: Weighted average of velocities
            # Endpoint velocity is assumed to be 0
            v_weighted = (w_gate_vel * gate_vel_k + 
                          w_form_vel * form_vel_k + 
                          w_end_vel * 0.0) / denom_vel
            
            # Acceleration reference: Weighted average of accelerations
            # Endpoint acceleration is assumed to be 0
            a_weighted = (w_gate_acc * gate_acc_k + 
                          w_form_acc * form_acc_traj[:, k, :] + 
                          w_end_acc * 0.0) / denom_acc
            
            x_ref_k = torch.cat([p_weighted, v_weighted, a_weighted], dim=1) # [B, 9]
            x_ref_seq.append(x_ref_k)
            Q_seq.append(Q_diag)
            
        x_ref_seq = torch.stack(x_ref_seq, dim=1) # [B, H, 9]
        Q_seq = torch.stack(Q_seq, dim=1)         # [B, H, 9]
        
        # === Solve LQR ===
        # 1. Extract simplified state (Pos, Vel, Acc)
        pos = quad_s0[:, 0:3]
        vel = quad_s0[:, 7:10]
        # Initial acceleration is now in quad_s0
        acc_0 = quad_s0[:, 10:13]
        x0_simple = torch.cat([pos, vel, acc_0], dim=1) # [B, 9]
        
        # 2. 方案一：准备SPD Q矩阵（如果可用）
        Q_matrices = None
        if Q_pos_matrix is not None:
            Q_matrices = {
                'Q_pos': Q_pos_matrix,
                'Q_vel': Q_vel_matrix,
                'Q_acc': Q_acc_matrix
            }
        
        # 3. Solve with anisotropic R (支持方案一的SPD Q矩阵)
        u_jerk, x_traj_simple = self.solve_lqr_batch(x0_simple, x_ref_seq, Q_seq, w_u, Q_matrices=Q_matrices)

        
        # === Flatness Transform & Output ===
        # Use the optimized acceleration from the first step (k=1) or current step (k=0) + jerk*dt
        # x_traj_simple: [B, H+1, 9] -> Pos, Vel, Acc
        # We use the acceleration at k=1 as the desired acceleration for the controller
        # This is because u_jerk is applied over [0, dt], resulting in acc at k=1
        acc_des = x_traj_simple[:, 1, 6:9]
        
        # Calculate yaw target pointing towards the goal
        # pos: [B, 3], goal_position: [B, 3]
        rel_pos = goal_position - pos
        yaw_target = torch.atan2(rel_pos[:, 1], rel_pos[:, 0]).unsqueeze(1) # [B, 1]
        
        thrust, quat_target = self.flatness_transform(acc_des, yaw_target=yaw_target)
        
        # Convert to [thrust, wx, wy, wz]
        current_quat = quad_s0[:, 3:7]
        opt_u = self.compute_control_command(thrust, quat_target, current_quat)
        
        # Reconstruct full state trajectory for visualization/output
        # x_traj_simple is [B, N+1, 9] (Pos, Vel, Acc)
        # We need to return [N+1, B, 13] (Pos, Quat, Vel, Acc) to support formation calculation
        B, N_plus_1, _ = x_traj_simple.shape
        x_pred_full = torch.zeros(B, N_plus_1, 13, device=self.device)
        x_pred_full[:, :, 0:3] = x_traj_simple[:, :, 0:3] # Pos
        x_pred_full[:, :, 7:10] = x_traj_simple[:, :, 3:6] # Vel
        x_pred_full[:, :, 10:13] = x_traj_simple[:, :, 6:9] # Acc
        
        # Fill quat with target quat (expanded) - simplified
        x_pred_full[:, :, 3:7] = quat_target.unsqueeze(1).expand(-1, N_plus_1, -1)
        
        # Transpose to match expected output [N+1, B, 13]
        x_pred_full = x_pred_full.transpose(0, 1) # [N+1, B, 13]
        
        return opt_u, x_pred_full

    def compute_control_command(self, thrust, quat_target, current_quat):
        # Simple P controller for attitude
        curr_q_inv = current_quat.clone()
        curr_q_inv[:, 1:] = -curr_q_inv[:, 1:]
        
        w1, x1, y1, z1 = quat_target[:, 0], quat_target[:, 1], quat_target[:, 2], quat_target[:, 3]
        w2, x2, y2, z2 = curr_q_inv[:, 0], curr_q_inv[:, 1], curr_q_inv[:, 2], curr_q_inv[:, 3]
        
        q_err_w = w1*w2 - x1*x2 - y1*y2 - z1*z2
        q_err_x = w1*x2 + x1*w2 + y1*z2 - z1*y2
        q_err_y = w1*y2 - x1*z2 + y1*w2 + z1*x2
        q_err_z = w1*z2 + x1*y2 - y1*x2 + z1*w2
        
        # [完美方案] 设置 tau 为仿真步长的 6-8 倍
        # dt = 0.016 -> tau ≈ 0.1s (10Hz 带宽)
        # 这保证了离散控制的稳定性，同时符合真实物理特性
        # tau = 6.0 * self.dt 
        tau = self.dt
        
        sign_w = torch.sign(q_err_w).unsqueeze(1)
        q_err_xyz = torch.stack([q_err_x, q_err_y, q_err_z], dim=1)
        
        omega_cmd = (2.0 / tau) * sign_w * q_err_xyz
        
        # Clamp angular velocity
        omega_xy = torch.clamp(omega_cmd[:, 0:2], -self.w_max_xy, self.w_max_xy)
        omega_z = torch.clamp(omega_cmd[:, 2:3], -self.w_max_yaw, self.w_max_yaw)
        omega_cmd = torch.cat([omega_xy, omega_z], dim=1)
        
        return torch.cat([thrust, omega_cmd], dim=1)

    def solve_lqr_batch(self, x0, x_ref_seq, Q_seq, R_diag, Q_matrices=None):
        """
        求解有限时域 LQR 问题 (Time-Varying)
        J = sum (x_k - x_ref_k)^T Q_k (x_k - x_ref_k) + u_k^T R u_k
        
        方案一扩展：支持非对角SPD Q矩阵
        
        Args:
            x0: 初始状态 [B, 9]
            x_ref_seq: 参考轨迹 [B, H, 9]
            Q_seq: 对角线权重 [B, H, 9] (兼容模式)
            R_diag: 控制权重 [B, 3]
            Q_matrices: SPD Q矩阵字典（方案一），包含 Q_pos, Q_vel, Q_acc [B, 3, 3]
        """
        B_size = x0.shape[0]
        
        # R is constant over horizon in this impl
        R = torch.diag_embed(R_diag) # [B, 3, 3]
        
        # === 方案一：构建完整的9x9 Q矩阵 ===
        use_spd = Q_matrices is not None and 'Q_pos' in Q_matrices
        
        if use_spd:
            # 使用SPD Q矩阵构建完整的9x9块对角矩阵
            Q_pos = Q_matrices['Q_pos']  # [B, 3, 3]
            Q_vel = Q_matrices['Q_vel']  # [B, 3, 3]
            Q_acc = Q_matrices['Q_acc']  # [B, 3, 3]
            
            # 构建9x9块对角Q矩阵
            Q_full = torch.zeros(B_size, 9, 9, device=self.device)
            Q_full[:, 0:3, 0:3] = Q_pos
            Q_full[:, 3:6, 3:6] = Q_vel
            Q_full[:, 6:9, 6:9] = Q_acc
            
            # 使用最后一步的Q作为终端代价
            P = Q_full.clone()
        else:
            # 原始对角线模式
            # Initialize P with terminal cost (last Q)
            # Handle case where Q_seq is only position weights (3D)
            if Q_seq.shape[-1] == 3:
                Q_terminal = torch.cat([Q_seq[:, -1, :], torch.zeros_like(Q_seq[:, -1, :])], dim=1)
            else:
                Q_terminal = Q_seq[:, -1, :]
                
            P = torch.diag_embed(Q_terminal) # [B, 9, 9]
        
        # Expand A, B
        A = self.A.unsqueeze(0).expand(B_size, -1, -1)
        B = self.B.unsqueeze(0).expand(B_size, -1, -1)
        
        K_list = []
        
        # Backward Pass
        # P_k = Q + A^T P_{k+1} A - A^T P_{k+1} B (R + B^T P_{k+1} B)^{-1} B^T P_{k+1} A
        # K_k = Q_{uu}^{-1} Q_{ux}
        # Q_uu = R + B^T * P_{k+1} * B
        # Q_ux = B^T * P_{k+1} * A


        for k in range(self.H - 1, -1, -1):
            if use_spd:
                # 方案一：使用完整的SPD Q矩阵
                Q_k = Q_full
            else:
                # 原始对角线模式
                if Q_seq.shape[-1] == 3:
                    Q_k_diag = torch.cat([Q_seq[:, k, :], torch.zeros_like(Q_seq[:, k, :])], dim=1)
                else:
                    Q_k_diag = Q_seq[:, k, :]
                    
                Q_k = torch.diag_embed(Q_k_diag)
            
            # PA = P_{k+1} * A
            PA = torch.bmm(P, A)
            # PB = P_{k+1} * B
            PB = torch.bmm(P, B)
            AT = A.transpose(1, 2)
            BT = B.transpose(1, 2)
            
            Q_uu = R + torch.bmm(BT, PB)
            Q_ux = torch.bmm(BT, PA)

            # Q_xx = Q + A^T * P_{k+1} * A
            # 这是如果不控制，状态 x 自身带来的未来总代价
            Q_xx = Q_k + torch.bmm(AT, PA)
            
            K = -torch.linalg.solve(Q_uu, Q_ux)
            K_list.insert(0, K)
            
            KT = K.transpose(1, 2)
            P = Q_xx + torch.bmm(KT, Q_ux)
            
        # Forward Pass
        x_curr = x0
        x_traj = [x0]
        u_opt_first = None
        
        for k in range(self.H):
            K = K_list[k]
            x_ref_k = x_ref_seq[:, k, :]
            error = x_curr - x_ref_k
            u = torch.bmm(K, error.unsqueeze(2)).squeeze(2)
            
            if k == 0:
                u_opt_first = u
            
            x_next = torch.bmm(A, x_curr.unsqueeze(2)).squeeze(2) + torch.bmm(B, u.unsqueeze(2)).squeeze(2)
            x_traj.append(x_next)
            x_curr = x_next
            
        x_traj = torch.stack(x_traj, dim=1) # [B, H+1, 6]
        
        # Thrust/Acc Limits
        # T_min/m <= ||a+g|| <= T_max/m
        # We approximate this by clamping the norm of (a+g)
        # But LQR produces 'a'.
        # Let's just clamp 'a' components for now as a simple box constraint proxy
        # or better: scale 'a' if it violates thrust limits.
        
        # Apply simple box clamp for stability
        # u_opt_first = torch.clamp(u_opt_first, -2*self.g, 2*self.g)
        
        return u_opt_first, x_traj

    def flatness_transform(self, acc_des, yaw_target=0.0):
        """
        将期望加速度转换为推力和目标姿态 (四元数)
        acc_des: [B, 3] 期望加速度 (不包含重力)
        """
        # 1. 加上重力补偿
        # 目标推力向量 F_des = m * (a_des + g)
        g_vec = torch.tensor([0.0, 0.0, self.g], device=self.device).expand_as(acc_des)
        t_vec = self.mass * (acc_des + g_vec)
        
        # 2. 计算总推力 (标量)
        thrust = torch.norm(t_vec, dim=1, keepdim=True) # [B, 1]
        
        # Clamp thrust
        thrust = torch.clamp(thrust, self.thrust_min, self.thrust_max)
        
        # 3. 计算目标姿态 (旋转矩阵 -> 四元数)
        # 机体 Z 轴 (z_b) 应与推力向量方向一致
        z_b = t_vec / (thrust + 1e-6)
        
        # 构建参考向量 (基于 yaw_target)
        # x_c = [cos(psi), sin(psi), 0]
        if isinstance(yaw_target, float):
            yaw_target = torch.full((acc_des.shape[0], 1), yaw_target, device=self.device)
            
        c_psi = torch.cos(yaw_target)
        s_psi = torch.sin(yaw_target)
        z_zero = torch.zeros_like(c_psi)
        x_c = torch.cat([c_psi, s_psi, z_zero], dim=1)
        
        # 机体 Y 轴: y_b = (z_b x x_c) / ||...||
        y_b = torch.cross(z_b, x_c, dim=1)
        y_b = y_b / (torch.norm(y_b, dim=1, keepdim=True) + 1e-6)
        
        # 机体 X 轴: x_b = y_b x z_b
        x_b = torch.cross(y_b, z_b, dim=1)
        
        # 构造旋转矩阵 R = [x_b, y_b, z_b]
        R = torch.stack([x_b, y_b, z_b], dim=2) # [B, 3, 3]
        
        # 旋转矩阵转四元数
        quat = self.rotation_matrix_to_quaternion(R)
        
        return thrust, quat

    def rotation_matrix_to_quaternion(self, R):
        """
        将旋转矩阵转换为四元数 [w, x, y, z]
        R: [B, 3, 3]
        """
        batch_size = R.shape[0]
        
        trace = R[:, 0, 0] + R[:, 1, 1] + R[:, 2, 2]
        q = torch.zeros(batch_size, 4, device=R.device)
        
        # Case 1: Trace > 0
        mask_pos = trace > 0
        if mask_pos.any():
            S = torch.sqrt(trace[mask_pos] + 1.0) * 2
            q[mask_pos, 0] = 0.25 * S
            q[mask_pos, 1] = (R[mask_pos, 2, 1] - R[mask_pos, 1, 2]) / S
            q[mask_pos, 2] = (R[mask_pos, 0, 2] - R[mask_pos, 2, 0]) / S
            q[mask_pos, 3] = (R[mask_pos, 1, 0] - R[mask_pos, 0, 1]) / S
            
        # Case 2: Trace <= 0 (Simplified fallback)
        mask_neg = ~mask_pos
        if mask_neg.any():
             # Just identity for now to avoid complexity in this snippet
             q[mask_neg, 0] = 1.0
        
        # 归一化
        q = q / (torch.norm(q, dim=1, keepdim=True) + 1e-6)
        return q
