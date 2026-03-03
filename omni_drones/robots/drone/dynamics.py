# MIT License
#
# Copyright (c) 2023 Botian Xu, Tsinghua University
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

"""
四旋翼动力学模型 (Quadrotor Dynamics)

提供基于数学模型的无人机状态积分，可替代 Isaac Sim 物理引擎
用于快速训练和确保训练-测试一致性
"""

import torch
import torch.nn as nn


class QuadrotorDynamics(nn.Module):
    """
    四旋翼无人机动力学模型 (基于四元数姿态表示)
    
    状态向量: x = [px, py, pz, qw, qx, qy, qz, vx, vy, vz]
    控制输入: u = [thrust_force, wx, wy, wz]
    
    使用显式欧拉积分 (可扩展为 RK4)
    """
    
    def __init__(self, mass=0.716, g=9.81, dt=0.01):
        """
        Args:
            mass: 无人机质量 [kg]
            g: 重力加速度 [m/s²]
            dt: 时间步长 [s]
        """
        super().__init__()
        self.mass = mass
        self.g = g
        self.dt = dt
        
    def forward(self, x, u):
        """
        状态积分: x_{k+1} = f(x_k, u_k)
        
        Args:
            x: [batch, 10] 当前状态 (px, py, pz, qw, qx, qy, qz, vx, vy, vz)
            u: [batch, 4] 控制输入 (thrust_force [N], wx, wy, wz [rad/s])
            
        Returns:
            x_next: [batch, 10] 下一时刻状态
        """
        # 提取状态分量
        pos = x[:, :3]          # 位置 [batch, 3]
        quat = x[:, 3:7]        # 四元数 [batch, 4] (qw, qx, qy, qz)
        vel = x[:, 7:10]        # 线速度 [batch, 3]
        
        # 提取控制输入
        thrust = u[:, 0:1]      # 推力 (力，非加速度) [batch, 1]
        omega = u[:, 1:4]       # 角速度 [batch, 3]
        
        # === 1. 位置积分 ===
        # p_{k+1} = p_k + v_k * dt
        pos_next = pos + vel * self.dt
        
        # === 2. 速度积分 ===
        # v_{k+1} = v_k + a_k * dt
        # a = (R * [0, 0, T/m]) - [0, 0, g]
        
        # 计算推力在世界坐标系中的方向 (通过四元数旋转)
        # R * [0, 0, 1] 的结果 (四元数旋转公式)
        qw, qx, qy, qz = quat[:, 0:1], quat[:, 1:2], quat[:, 2:3], quat[:, 3:4]
        
        # 旋转矩阵第三列 (Z轴方向在世界坐标系中的表示)
        thrust_direction_x = 2 * (qx * qz + qw * qy)
        thrust_direction_y = 2 * (qy * qz - qw * qx)
        thrust_direction_z = qw**2 - qx**2 - qy**2 + qz**2
        
        # 推力产生的加速度
        acc_thrust = torch.cat([
            thrust_direction_x * thrust / self.mass,
            thrust_direction_y * thrust / self.mass,
            thrust_direction_z * thrust / self.mass
        ], dim=1)
        
        # 重力加速度
        acc_gravity = torch.tensor([0.0, 0.0, -self.g], device=x.device).unsqueeze(0)
        
        # 总加速度
        acc = acc_thrust + acc_gravity
        vel_next = vel + acc * self.dt
        
        # === 3. 姿态积分 (四元数) ===
        # q_{k+1} = q_k + 0.5 * q_k ⊗ [0, ω] * dt
        
        # 构造纯虚四元数 [0, wx, wy, wz]
        omega_quat = torch.cat([
            torch.zeros_like(omega[:, 0:1]),
            omega
        ], dim=1)  # [batch, 4]
        
        # 四元数乘法: q ⊗ ω_quat
        # q = (qw, qx, qy, qz), ω = (0, wx, wy, wz)
        # 结果 = (w1*w2 - x1*x2 - y1*y2 - z1*z2,
        #         w1*x2 + x1*w2 + y1*z2 - z1*y2,
        #         w1*y2 - x1*z2 + y1*w2 + z1*x2,
        #         w1*z2 + x1*y2 - y1*x2 + z1*w2)
        
        w1, x1, y1, z1 = qw, qx, qy, qz
        w2, x2, y2, z2 = omega_quat[:, 0:1], omega_quat[:, 1:2], omega_quat[:, 2:3], omega_quat[:, 3:4]
        
        q_dot_w = 0.5 * (-x1*x2 - y1*y2 - z1*z2)
        q_dot_x = 0.5 * (w1*x2 + y1*z2 - z1*y2)
        q_dot_y = 0.5 * (w1*y2 - x1*z2 + z1*x2)
        q_dot_z = 0.5 * (w1*z2 + x1*y2 - y1*x2)
        
        q_dot = torch.cat([q_dot_w, q_dot_x, q_dot_y, q_dot_z], dim=1)
        
        # 积分
        quat_next = quat + q_dot * self.dt
        
        # 归一化四元数 (保持单位长度)
        quat_next = quat_next / torch.norm(quat_next, dim=1, keepdim=True)
        
        # === 返回新状态 ===
        x_next = torch.cat([pos_next, quat_next, vel_next], dim=1)
        
        return x_next


class QuadrotorDynamicsRK4(QuadrotorDynamics):
    """
    使用 Runge-Kutta 4 阶积分的四旋翼动力学模型
    更高精度，适合更大的时间步长
    """
    
    def forward(self, x, u):
        """
        RK4 积分
        """
        def f(state, control):
            """状态导数函数"""
            # 使用父类的欧拉积分逻辑计算导数
            # 注意：这里需要重新实现为导数形式
            pos = state[:, :3]
            quat = state[:, 3:7]
            vel = state[:, 7:10]
            
            thrust = control[:, 0:1]
            omega = control[:, 1:4]
            
            # 位置导数 = 速度
            pos_dot = vel
            
            # 速度导数 = 加速度
            qw, qx, qy, qz = quat[:, 0:1], quat[:, 1:2], quat[:, 2:3], quat[:, 3:4]
            thrust_direction_x = 2 * (qx * qz + qw * qy)
            thrust_direction_y = 2 * (qy * qz - qw * qx)
            thrust_direction_z = qw**2 - qx**2 - qy**2 + qz**2
            
            acc_thrust = torch.cat([
                thrust_direction_x * thrust / self.mass,
                thrust_direction_y * thrust / self.mass,
                thrust_direction_z * thrust / self.mass
            ], dim=1)
            
            acc_gravity = torch.tensor([0.0, 0.0, -self.g], device=state.device).unsqueeze(0)
            vel_dot = acc_thrust + acc_gravity
            
            # 四元数导数
            omega_quat = torch.cat([torch.zeros_like(omega[:, 0:1]), omega], dim=1)
            w1, x1, y1, z1 = qw, qx, qy, qz
            w2, x2, y2, z2 = omega_quat[:, 0:1], omega_quat[:, 1:2], omega_quat[:, 2:3], omega_quat[:, 3:4]
            
            q_dot_w = 0.5 * (-x1*x2 - y1*y2 - z1*z2)
            q_dot_x = 0.5 * (w1*x2 + y1*z2 - z1*y2)
            q_dot_y = 0.5 * (w1*y2 - x1*z2 + z1*x2)
            q_dot_z = 0.5 * (w1*z2 + x1*y2 - y1*x2)
            
            quat_dot = torch.cat([q_dot_w, q_dot_x, q_dot_y, q_dot_z], dim=1)
            
            return torch.cat([pos_dot, quat_dot, vel_dot], dim=1)
        
        # RK4 步骤
        k1 = f(x, u)
        k2 = f(x + 0.5 * self.dt * k1, u)
        k3 = f(x + 0.5 * self.dt * k2, u)
        k4 = f(x + self.dt * k3, u)
        
        x_next = x + (self.dt / 6.0) * (k1 + 2*k2 + 2*k3 + k4)
        
        # 归一化四元数
        quat_next = x_next[:, 3:7]
        quat_next = quat_next / torch.norm(quat_next, dim=1, keepdim=True)
        x_next[:, 3:7] = quat_next
        
        return x_next
