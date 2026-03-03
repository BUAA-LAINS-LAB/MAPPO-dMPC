"""
FormationGateTraversal环境的观测索引管理模块
提供集中化的观测字段访问接口，便于维护和修改
"""

import torch
from dataclasses import dataclass
from typing import Dict, Tuple, Optional, Union


@dataclass
class ObservationIndices:
    """
    FormationGateTraversal环境64维观测的索引定义
    
    观测结构（总计64维）：
    - endpoint_info: 0-3 (4维) - 终点信息 [相对位置(3), 距离(1)]
    - formation_target: 4-6 (3维) - 编队目标误差 [dx, dy, dz]
    - gate_info: 7-24 (18维) - 门信息 [4个角点坐标(12) + 其他信息(6)]
    - obs_others: 25-50 (26维) - 其他无人机状态 [2个无人机 × 13维状态]
    - obs_self: 51-63 (13维) - 本无人机状态 [位置(3) + 姿态(4) + 速度(3) + 角速度(3)]
    """
    
    # 顶层字段边界
    endpoint_start: int = 0
    endpoint_end: int = 4
    
    formation_start: int = 4
    formation_end: int = 7
    
    gate_start: int = 7
    gate_end: int = 25
    
    others_start: int = 25
    others_end: int = 51
    
    self_start: int = 51
    self_end: int = 64
    
    # 细分字段索引（相对于各自的起始位置）
    # endpoint_info 内部结构
    endpoint_relative_pos: Tuple[int, int] = (0, 3)  # 相对终点位置
    endpoint_distance: Tuple[int, int] = (3, 4)      # 到终点的距离
    
    # formation_target 内部结构（全部都是位置误差）
    formation_error: Tuple[int, int] = (0, 3)        # 编队位置误差
    
    # gate_info 内部结构
    gate_corners: Tuple[int, int] = (0, 12)          # 门的4个角点坐标 (4×3)
    gate_additional: Tuple[int, int] = (12, 18)      # 门的其他信息
    
    # obs_self 内部结构（相对于self_start）
    self_position: Tuple[int, int] = (0, 3)          # 位置 [px, py, pz]
    self_orientation: Tuple[int, int] = (3, 7)       # 四元数 [qw, qx, qy, qz]
    self_velocity: Tuple[int, int] = (7, 10)         # 线速度 [vx, vy, vz]
    self_angular_vel: Tuple[int, int] = (10, 13)     # 角速度 [wx, wy, wz]
    
    # obs_others 内部结构（每个其他无人机13维）
    other_drone_dim: int = 13                         # 每个其他无人机的状态维度
    
    @property
    def total_dim(self) -> int:
        """观测总维度"""
        return 64


class ObservationExtractor:
    """
    观测提取器，提供便捷的观测字段访问接口
    """
    
    def __init__(self):
        self.indices = ObservationIndices()
    
    def validate_observation(self, obs: torch.Tensor) -> bool:
        """
        验证观测向量的维度是否正确
        
        Args:
            obs: 观测向量 [batch_size, obs_dim]
            
        Returns:
            bool: 是否有效
        """
        if obs.dim() != 2:
            return False
        return obs.shape[1] == self.indices.total_dim
    
    def get_endpoint_info(self, obs: torch.Tensor) -> torch.Tensor:
        """
        提取终点信息
        
        Args:
            obs: 观测向量 [batch_size, 64]
            
        Returns:
            endpoint_info: [batch_size, 4] - [相对位置(3), 距离(1)]
        """
        self._validate_obs(obs)
        return obs[:, self.indices.endpoint_start:self.indices.endpoint_end]
    
    def get_endpoint_relative_position(self, obs: torch.Tensor) -> torch.Tensor:
        """
        提取相对终点位置
        
        Args:
            obs: 观测向量 [batch_size, 64]
            
        Returns:
            relative_pos: [batch_size, 3]
        """
        endpoint_info = self.get_endpoint_info(obs)
        start, end = self.indices.endpoint_relative_pos
        return endpoint_info[:, start:end]
    
    def get_formation_error(self, obs: torch.Tensor) -> torch.Tensor:
        """
        提取编队位置误差
        
        Args:
            obs: 观测向量 [batch_size, 64]
            
        Returns:
            formation_error: [batch_size, 3] - 编队位置误差向量
        """
        self._validate_obs(obs)
        return obs[:, self.indices.formation_start:self.indices.formation_end]
    
    def get_gate_info(self, obs: torch.Tensor) -> torch.Tensor:
        """
        提取完整门信息
        
        Args:
            obs: 观测向量 [batch_size, 64]
            
        Returns:
            gate_info: [batch_size, 18]
        """
        self._validate_obs(obs)
        return obs[:, self.indices.gate_start:self.indices.gate_end]
    
    def get_gate_corners(self, obs: torch.Tensor) -> torch.Tensor:
        """
        提取门的角点坐标
        
        Args:
            obs: 观测向量 [batch_size, 64]
            
        Returns:
            gate_corners: [batch_size, 4, 3] - 4个角点的3D坐标
        """
        gate_info = self.get_gate_info(obs)
        start, end = self.indices.gate_corners
        corners_flat = gate_info[:, start:end]  # [batch_size, 12]
        return corners_flat.reshape(-1, 4, 3)   # [batch_size, 4, 3]
    
    def get_self_state(self, obs: torch.Tensor) -> torch.Tensor:
        """
        提取本无人机完整状态
        
        Args:
            obs: 观测向量 [batch_size, 64]
            
        Returns:
            self_state: [batch_size, 13]
        """
        self._validate_obs(obs)
        return obs[:, self.indices.self_start:self.indices.self_end]
    
    def get_self_position(self, obs: torch.Tensor) -> torch.Tensor:
        """
        提取本无人机位置
        
        Args:
            obs: 观测向量 [batch_size, 64]
            
        Returns:
            position: [batch_size, 3] - [px, py, pz]
        """
        self_state = self.get_self_state(obs)
        start, end = self.indices.self_position
        return self_state[:, start:end]
    
    def get_self_mpc_state(self, obs: torch.Tensor) -> torch.Tensor:
        """
        提取MPC所需的10维状态（位置+姿态+速度）
        
        Args:
            obs: 观测向量 [batch_size, 64]
            
        Returns:
            mpc_state: [batch_size, 10] - [位置(3) + 姿态(4) + 速度(3)]
        """
        self_state = self.get_self_state(obs)
        return self_state[:, :10]  # 前10维
    
    def get_others_states(self, obs: torch.Tensor) -> torch.Tensor:
        """
        提取其他无人机状态
        
        Args:
            obs: 观测向量 [batch_size, 64]
            
        Returns:
            others_states: [batch_size, 26] - 2个其他无人机的状态
        """
        self._validate_obs(obs)
        return obs[:, self.indices.others_start:self.indices.others_end]
    
    def get_other_drone_state(self, obs: torch.Tensor, drone_idx: int) -> torch.Tensor:
        """
        提取特定其他无人机的状态
        
        Args:
            obs: 观测向量 [batch_size, 64]
            drone_idx: 无人机索引 (0 或 1)
            
        Returns:
            drone_state: [batch_size, 13]
        """
        if drone_idx not in [0, 1]:
            raise ValueError(f"drone_idx must be 0 or 1, got {drone_idx}")
        
        others_states = self.get_others_states(obs)
        start = drone_idx * self.indices.other_drone_dim
        end = start + self.indices.other_drone_dim
        return others_states[:, start:end]
    
    # 便捷的组合方法
    def get_gate_center(self, obs: torch.Tensor) -> torch.Tensor:
        """
        计算门中心位置
        
        Args:
            obs: 观测向量 [batch_size, 64]
            
        Returns:
            gate_center: [batch_size, 3] - 门中心坐标
        """
        gate_corners = self.get_gate_corners(obs)  # [batch_size, 4, 3]
        return gate_corners.mean(dim=1)            # [batch_size, 3]
    
    def get_formation_target_position(self, obs: torch.Tensor) -> torch.Tensor:
        """
        计算理想编队位置
        
        根据FormationGateTraversal的定义：
        formation_error = current_position - ideal_formation_position
        因此 ideal_formation_position = current_position - formation_error
        
        Args:
            obs: 观测向量 [batch_size, 64]
            
        Returns:
            formation_target_pos: [batch_size, 3] - 理想编队位置
        """
        current_pos = self.get_self_position(obs)      # [batch_size, 3]
        formation_error = self.get_formation_error(obs) # [batch_size, 3]
        return current_pos - formation_error
    
    def get_endpoint_target_position(self, obs: torch.Tensor) -> torch.Tensor:
        """
        计算绝对终点位置
        
        Args:
            obs: 观测向量 [batch_size, 64]
            
        Returns:
            endpoint_target_pos: [batch_size, 3] - 绝对终点位置
        """
        current_pos = self.get_self_position(obs)           # [batch_size, 3]
        relative_endpoint = self.get_endpoint_relative_position(obs)  # [batch_size, 3]
        return current_pos + relative_endpoint
    
    def _validate_obs(self, obs: torch.Tensor) -> None:
        """内部验证方法"""
        if not self.validate_observation(obs):
            raise ValueError(f"观测向量维度错误: 期望[batch_size, {self.indices.total_dim}]，"
                           f"实际{list(obs.shape)}")


# 全局观测提取器实例
observation_extractor = ObservationExtractor()


def extract_obs_field(obs: torch.Tensor, field_name: str, **kwargs) -> torch.Tensor:
    """
    便捷函数：提取观测字段
    
    Args:
        obs: 观测向量 [batch_size, 64]
        field_name: 字段名称
        **kwargs: 额外参数（如drone_idx）
        
    Returns:
        field_value: 提取的字段值
    """
    extractor = observation_extractor
    
    if field_name == "endpoint_info":
        return extractor.get_endpoint_info(obs)
    elif field_name == "endpoint_relative_position":
        return extractor.get_endpoint_relative_position(obs)
    elif field_name == "formation_error":
        return extractor.get_formation_error(obs)
    elif field_name == "gate_info":
        return extractor.get_gate_info(obs)
    elif field_name == "gate_corners":
        return extractor.get_gate_corners(obs)
    elif field_name == "gate_center":
        return extractor.get_gate_center(obs)
    elif field_name == "self_state":
        return extractor.get_self_state(obs)
    elif field_name == "self_position":
        return extractor.get_self_position(obs)
    elif field_name == "self_mpc_state":
        return extractor.get_self_mpc_state(obs)
    elif field_name == "others_states":
        return extractor.get_others_states(obs)
    elif field_name == "other_drone_state":
        drone_idx = kwargs.get("drone_idx", 0)
        return extractor.get_other_drone_state(obs, drone_idx)
    elif field_name == "formation_target_position":
        return extractor.get_formation_target_position(obs)
    elif field_name == "endpoint_target_position":
        return extractor.get_endpoint_target_position(obs)
    else:
        raise ValueError(f"未知的观测字段: {field_name}")