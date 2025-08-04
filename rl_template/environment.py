"""
强化学习环境基类
定义了强化学习环境的标准接口
"""

import numpy as np
from abc import ABC, abstractmethod
from typing import Tuple, Any, Dict, Optional


class Environment(ABC):
    """强化学习环境基类"""
    
    def __init__(self):
        self.state_dim = None
        self.action_dim = None
        self.current_state = None
        self.episode_step = 0
        self.max_episode_steps = 1000
        
    @abstractmethod
    def reset(self) -> np.ndarray:
        """
        重置环境到初始状态
        Returns:
            initial_state: 初始状态
        """
        pass
    
    @abstractmethod
    def step(self, action: int) -> Tuple[np.ndarray, float, bool, Dict]:
        """
        执行一个动作
        Args:
            action: 要执行的动作
        Returns:
            next_state: 下一个状态
            reward: 奖励
            done: 是否结束
            info: 额外信息
        """
        pass
    
    @abstractmethod
    def get_state_dim(self) -> int:
        """获取状态空间维度"""
        pass
    
    @abstractmethod
    def get_action_dim(self) -> int:
        """获取动作空间维度"""
        pass
    
    def render(self) -> None:
        """渲染环境（可选实现）"""
        pass


class CartPoleEnvironment(Environment):
    """
    简单的CartPole环境示例
    这是一个经典的控制问题
    """
    
    def __init__(self):
        super().__init__()
        self.state_dim = 4  # [位置, 速度, 角度, 角速度]
        self.action_dim = 2  # [向左, 向右]
        self.max_episode_steps = 500
        
        # 物理参数
        self.gravity = 9.8
        self.masscart = 1.0
        self.masspole = 0.1
        self.total_mass = (self.masspole + self.masscart)
        self.length = 0.5
        self.polemass_length = (self.masspole * self.length)
        self.force_mag = 10.0
        self.tau = 0.02  # 时间步长
        
        # 终止条件
        self.theta_threshold_radians = 12 * 2 * np.pi / 360
        self.x_threshold = 2.4
        
        self.reset()
    
    def reset(self) -> np.ndarray:
        """重置环境"""
        self.current_state = np.random.uniform(low=-0.05, high=0.05, size=(4,))
        self.episode_step = 0
        return self.current_state.copy()
    
    def step(self, action: int) -> Tuple[np.ndarray, float, bool, Dict]:
        """执行动作"""
        x, x_dot, theta, theta_dot = self.current_state
        force = self.force_mag if action == 1 else -self.force_mag
        
        # 物理计算
        costheta = np.cos(theta)
        sintheta = np.sin(theta)
        
        temp = (force + self.polemass_length * theta_dot ** 2 * sintheta) / self.total_mass
        thetaacc = (self.gravity * sintheta - costheta * temp) / (
            self.length * (4.0 / 3.0 - self.masspole * costheta ** 2 / self.total_mass)
        )
        xacc = temp - self.polemass_length * thetaacc * costheta / self.total_mass
        
        # 更新状态
        x = x + self.tau * x_dot
        x_dot = x_dot + self.tau * xacc
        theta = theta + self.tau * theta_dot
        theta_dot = theta_dot + self.tau * thetaacc
        
        self.current_state = np.array([x, x_dot, theta, theta_dot])
        self.episode_step += 1
        
        # 判断是否结束
        done = bool(
            x < -self.x_threshold
            or x > self.x_threshold
            or theta < -self.theta_threshold_radians
            or theta > self.theta_threshold_radians
            or self.episode_step >= self.max_episode_steps
        )
        
        # 计算奖励
        if not done:
            reward = 1.0
        elif self.episode_step >= self.max_episode_steps:
            reward = 1.0  # 达到最大步数
        else:
            reward = 0.0  # 提前结束
        
        info = {
            'episode_step': self.episode_step,
            'x': x,
            'theta': theta
        }
        
        return self.current_state.copy(), reward, done, info
    
    def get_state_dim(self) -> int:
        return self.state_dim
    
    def get_action_dim(self) -> int:
        return self.action_dim
    
    def render(self) -> None:
        """简单的文本渲染"""
        x, _, theta, _ = self.current_state
        print(f"步数: {self.episode_step}, 位置: {x:.2f}, 角度: {theta:.2f}")


# Gym环境包装器
class GymEnvironmentWrapper(Environment):
    """
    OpenAI Gym环境包装器
    用于集成标准的Gym环境
    """
    
    def __init__(self, env_name: str):
        super().__init__()
        try:
            import gym
            self.env = gym.make(env_name)
            self.state_dim = self.env.observation_space.shape[0]
            if hasattr(self.env.action_space, 'n'):
                self.action_dim = self.env.action_space.n
            else:
                self.action_dim = self.env.action_space.shape[0]
        except ImportError:
            raise ImportError("需要安装gym库: pip install gym")
    
    def reset(self) -> np.ndarray:
        self.current_state = self.env.reset()
        if isinstance(self.current_state, tuple):
            self.current_state = self.current_state[0]
        return self.current_state
    
    def step(self, action: int) -> Tuple[np.ndarray, float, bool, Dict]:
        result = self.env.step(action)
        if len(result) == 4:
            state, reward, done, info = result
        else:
            state, reward, terminated, truncated, info = result
            done = terminated or truncated
        
        self.current_state = state
        return state, reward, done, info
    
    def get_state_dim(self) -> int:
        return self.state_dim
    
    def get_action_dim(self) -> int:
        return self.action_dim
    
    def render(self) -> None:
        self.env.render()
    
    def close(self):
        self.env.close()