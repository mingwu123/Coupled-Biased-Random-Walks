"""
深度Q网络(DQN)智能体实现
包含标准DQN和各种改进版本
"""

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import numpy as np
import random
import copy
from typing import Optional, Tuple, Dict, Any
import os

from .network import DQNNetwork, DuelingDQNNetwork, NoisyDQNNetwork
from .replay_buffer import ReplayBuffer, PrioritizedReplayBuffer


class DQNAgent:
    """
    深度Q网络智能体
    实现了标准的DQN算法
    """
    
    def __init__(self, 
                 state_dim: int, 
                 action_dim: int,
                 lr: float = 1e-3,
                 gamma: float = 0.99,
                 epsilon: float = 1.0,
                 epsilon_min: float = 0.01,
                 epsilon_decay: float = 0.995,
                 buffer_size: int = 10000,
                 batch_size: int = 32,
                 target_update_freq: int = 100,
                 device: str = 'auto',
                 seed: Optional[int] = None):
        """
        初始化DQN智能体
        Args:
            state_dim: 状态空间维度
            action_dim: 动作空间维度
            lr: 学习率
            gamma: 折扣因子
            epsilon: 初始探索率
            epsilon_min: 最小探索率
            epsilon_decay: 探索率衰减
            buffer_size: 回放缓冲区大小
            batch_size: 训练批次大小
            target_update_freq: 目标网络更新频率
            device: 计算设备
            seed: 随机种子
        """
        # 设置随机种子
        if seed is not None:
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
        
        # 设置设备
        if device == 'auto':
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)
        
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.lr = lr
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay
        self.batch_size = batch_size
        self.target_update_freq = target_update_freq
        
        # 创建网络
        self.q_network = DQNNetwork(state_dim, action_dim).to(self.device)
        self.target_network = DQNNetwork(state_dim, action_dim).to(self.device)
        
        # 初始化目标网络
        self.update_target_network()
        
        # 优化器
        self.optimizer = optim.Adam(self.q_network.parameters(), lr=lr)
        
        # 回放缓冲区
        self.memory = ReplayBuffer(buffer_size, seed)
        
        # 训练步数
        self.train_step = 0
        
        # 统计信息
        self.losses = []
        self.q_values = []
    
    def act(self, state: np.ndarray, training: bool = True) -> int:
        """
        选择动作
        Args:
            state: 当前状态
            training: 是否为训练模式
        Returns:
            选择的动作
        """
        # 训练模式下使用ε-贪婪策略
        if training and random.random() < self.epsilon:
            return random.randrange(self.action_dim)
        
        # 贪婪动作选择
        state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        with torch.no_grad():
            q_values = self.q_network(state_tensor)
            action = q_values.argmax().item()
        
        return action
    
    def remember(self, state: np.ndarray, action: int, reward: float, 
                next_state: np.ndarray, done: bool) -> None:
        """存储经验到回放缓冲区"""
        self.memory.push(state, action, reward, next_state, done)
    
    def train(self) -> Dict[str, float]:
        """
        训练网络
        Returns:
            训练统计信息
        """
        if len(self.memory) < self.batch_size:
            return {}
        
        # 从回放缓冲区采样
        states, actions, rewards, next_states, dones = self.memory.sample(self.batch_size)
        
        states = states.to(self.device)
        actions = actions.to(self.device)
        rewards = rewards.to(self.device)
        next_states = next_states.to(self.device)
        dones = dones.to(self.device)
        
        # 计算当前Q值
        current_q_values = self.q_network(states).gather(1, actions.unsqueeze(1))
        
        # 计算目标Q值
        with torch.no_grad():
            next_q_values = self.target_network(next_states).max(1)[0]
            target_q_values = rewards + (self.gamma * next_q_values * ~dones)
        
        # 计算损失
        loss = F.mse_loss(current_q_values.squeeze(), target_q_values)
        
        # 反向传播
        self.optimizer.zero_grad()
        loss.backward()
        
        # 梯度裁剪
        torch.nn.utils.clip_grad_norm_(self.q_network.parameters(), 1.0)
        
        self.optimizer.step()
        
        # 更新探索率
        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay
        
        # 更新目标网络
        self.train_step += 1
        if self.train_step % self.target_update_freq == 0:
            self.update_target_network()
        
        # 记录统计信息
        self.losses.append(loss.item())
        self.q_values.append(current_q_values.mean().item())
        
        return {
            'loss': loss.item(),
            'q_value': current_q_values.mean().item(),
            'epsilon': self.epsilon
        }
    
    def update_target_network(self) -> None:
        """更新目标网络"""
        self.target_network.load_state_dict(self.q_network.state_dict())
    
    def save(self, filepath: str) -> None:
        """保存模型"""
        torch.save({
            'q_network_state_dict': self.q_network.state_dict(),
            'target_network_state_dict': self.target_network.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'epsilon': self.epsilon,
            'train_step': self.train_step,
            'hyperparameters': {
                'state_dim': self.state_dim,
                'action_dim': self.action_dim,
                'lr': self.lr,
                'gamma': self.gamma,
                'epsilon_min': self.epsilon_min,
                'epsilon_decay': self.epsilon_decay,
                'batch_size': self.batch_size,
                'target_update_freq': self.target_update_freq
            }
        }, filepath)
        print(f"模型已保存到: {filepath}")
    
    def load(self, filepath: str) -> None:
        """加载模型"""
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"模型文件不存在: {filepath}")
        
        checkpoint = torch.load(filepath, map_location=self.device)
        
        self.q_network.load_state_dict(checkpoint['q_network_state_dict'])
        self.target_network.load_state_dict(checkpoint['target_network_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.epsilon = checkpoint['epsilon']
        self.train_step = checkpoint['train_step']
        
        print(f"模型已从 {filepath} 加载")


class DoubleDQNAgent(DQNAgent):
    """
    Double DQN智能体
    使用双网络来减少过估计偏差
    """
    
    def train(self) -> Dict[str, float]:
        """Double DQN训练"""
        if len(self.memory) < self.batch_size:
            return {}
        
        states, actions, rewards, next_states, dones = self.memory.sample(self.batch_size)
        
        states = states.to(self.device)
        actions = actions.to(self.device)
        rewards = rewards.to(self.device)
        next_states = next_states.to(self.device)
        dones = dones.to(self.device)
        
        # 当前Q值
        current_q_values = self.q_network(states).gather(1, actions.unsqueeze(1))
        
        # Double DQN: 使用主网络选择动作，目标网络评估
        with torch.no_grad():
            next_actions = self.q_network(next_states).argmax(1)
            next_q_values = self.target_network(next_states).gather(1, next_actions.unsqueeze(1)).squeeze()
            target_q_values = rewards + (self.gamma * next_q_values * ~dones)
        
        loss = F.mse_loss(current_q_values.squeeze(), target_q_values)
        
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.q_network.parameters(), 1.0)
        self.optimizer.step()
        
        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay
        
        self.train_step += 1
        if self.train_step % self.target_update_freq == 0:
            self.update_target_network()
        
        self.losses.append(loss.item())
        self.q_values.append(current_q_values.mean().item())
        
        return {
            'loss': loss.item(),
            'q_value': current_q_values.mean().item(),
            'epsilon': self.epsilon
        }


class DuelingDQNAgent(DQNAgent):
    """
    Dueling DQN智能体
    使用Dueling网络架构
    """
    
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        
        # 替换为Dueling网络
        self.q_network = DuelingDQNNetwork(self.state_dim, self.action_dim).to(self.device)
        self.target_network = DuelingDQNNetwork(self.state_dim, self.action_dim).to(self.device)
        
        self.update_target_network()
        self.optimizer = optim.Adam(self.q_network.parameters(), lr=self.lr)


class PrioritizedDQNAgent(DQNAgent):
    """
    优先级经验回放DQN智能体
    """
    
    def __init__(self, *args, alpha: float = 0.6, beta: float = 0.4, **kwargs):
        super().__init__(*args, **kwargs)
        
        # 替换为优先级回放缓冲区
        self.memory = PrioritizedReplayBuffer(
            kwargs.get('buffer_size', 10000), 
            alpha=alpha, 
            beta=beta,
            seed=kwargs.get('seed')
        )
    
    def train(self) -> Dict[str, float]:
        """优先级经验回放训练"""
        if len(self.memory) < self.batch_size:
            return {}
        
        states, actions, rewards, next_states, dones, weights, indices = self.memory.sample(self.batch_size)
        
        states = states.to(self.device)
        actions = actions.to(self.device)
        rewards = rewards.to(self.device)
        next_states = next_states.to(self.device)
        dones = dones.to(self.device)
        weights = weights.to(self.device)
        
        current_q_values = self.q_network(states).gather(1, actions.unsqueeze(1)).squeeze()
        
        with torch.no_grad():
            next_q_values = self.target_network(next_states).max(1)[0]
            target_q_values = rewards + (self.gamma * next_q_values * ~dones)
        
        # 计算TD误差
        td_errors = target_q_values - current_q_values
        
        # 加权损失
        loss = (weights * F.mse_loss(current_q_values, target_q_values, reduction='none')).mean()
        
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.q_network.parameters(), 1.0)
        self.optimizer.step()
        
        # 更新优先级
        priorities = abs(td_errors.detach().cpu().numpy()) + 1e-6
        self.memory.update_priorities(indices, priorities)
        
        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay
        
        self.train_step += 1
        if self.train_step % self.target_update_freq == 0:
            self.update_target_network()
        
        self.losses.append(loss.item())
        self.q_values.append(current_q_values.mean().item())
        
        return {
            'loss': loss.item(),
            'q_value': current_q_values.mean().item(),
            'epsilon': self.epsilon,
            'avg_priority': priorities.mean()
        }


class NoisyDQNAgent(DQNAgent):
    """
    NoisyNet DQN智能体
    使用参数噪声进行探索
    """
    
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        
        # 替换为Noisy网络
        self.q_network = NoisyDQNNetwork(self.state_dim, self.action_dim).to(self.device)
        self.target_network = NoisyDQNNetwork(self.state_dim, self.action_dim).to(self.device)
        
        self.update_target_network()
        self.optimizer = optim.Adam(self.q_network.parameters(), lr=self.lr)
        
        # NoisyNet不需要ε-贪婪
        self.epsilon = 0.0
    
    def act(self, state: np.ndarray, training: bool = True) -> int:
        """NoisyNet动作选择（不使用ε-贪婪）"""
        if training:
            self.q_network.reset_noise()
        
        state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        with torch.no_grad():
            q_values = self.q_network(state_tensor)
            action = q_values.argmax().item()
        
        return action
    
    def train(self) -> Dict[str, float]:
        """NoisyNet训练"""
        if len(self.memory) < self.batch_size:
            return {}
        
        # 重置噪声
        self.q_network.reset_noise()
        self.target_network.reset_noise()
        
        states, actions, rewards, next_states, dones = self.memory.sample(self.batch_size)
        
        states = states.to(self.device)
        actions = actions.to(self.device)
        rewards = rewards.to(self.device)
        next_states = next_states.to(self.device)
        dones = dones.to(self.device)
        
        current_q_values = self.q_network(states).gather(1, actions.unsqueeze(1))
        
        with torch.no_grad():
            next_q_values = self.target_network(next_states).max(1)[0]
            target_q_values = rewards + (self.gamma * next_q_values * ~dones)
        
        loss = F.mse_loss(current_q_values.squeeze(), target_q_values)
        
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.q_network.parameters(), 1.0)
        self.optimizer.step()
        
        self.train_step += 1
        if self.train_step % self.target_update_freq == 0:
            self.update_target_network()
        
        self.losses.append(loss.item())
        self.q_values.append(current_q_values.mean().item())
        
        return {
            'loss': loss.item(),
            'q_value': current_q_values.mean().item()
        }