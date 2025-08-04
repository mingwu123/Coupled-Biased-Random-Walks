"""
经验回放缓冲区实现
包含基础回放缓冲区和优先级经验回放
"""

import random
import numpy as np
import torch
from collections import deque, namedtuple
from typing import List, Tuple, Optional
import pickle


# 定义经验元组
Experience = namedtuple('Experience', ['state', 'action', 'reward', 'next_state', 'done'])


class ReplayBuffer:
    """
    标准经验回放缓冲区
    随机采样存储的经验进行训练
    """
    
    def __init__(self, capacity: int, seed: Optional[int] = None):
        """
        初始化回放缓冲区
        Args:
            capacity: 缓冲区最大容量
            seed: 随机种子
        """
        self.capacity = capacity
        self.buffer = deque(maxlen=capacity)
        self.experience = Experience
        
        if seed is not None:
            random.seed(seed)
            np.random.seed(seed)
    
    def push(self, state: np.ndarray, action: int, reward: float, 
             next_state: np.ndarray, done: bool) -> None:
        """
        添加经验到缓冲区
        Args:
            state: 当前状态
            action: 执行的动作
            reward: 获得的奖励
            next_state: 下一个状态
            done: 是否结束
        """
        experience = self.experience(state, action, reward, next_state, done)
        self.buffer.append(experience)
    
    def sample(self, batch_size: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, 
                                            torch.Tensor, torch.Tensor]:
        """
        从缓冲区采样一批经验
        Args:
            batch_size: 采样批次大小
        Returns:
            states, actions, rewards, next_states, dones
        """
        experiences = random.sample(self.buffer, batch_size)
        
        states = torch.FloatTensor([e.state for e in experiences])
        actions = torch.LongTensor([e.action for e in experiences])
        rewards = torch.FloatTensor([e.reward for e in experiences])
        next_states = torch.FloatTensor([e.next_state for e in experiences])
        dones = torch.BoolTensor([e.done for e in experiences])
        
        return states, actions, rewards, next_states, dones
    
    def __len__(self) -> int:
        """返回缓冲区当前大小"""
        return len(self.buffer)
    
    def save(self, filepath: str) -> None:
        """保存缓冲区到文件"""
        with open(filepath, 'wb') as f:
            pickle.dump(list(self.buffer), f)
    
    def load(self, filepath: str) -> None:
        """从文件加载缓冲区"""
        with open(filepath, 'rb') as f:
            experiences = pickle.load(f)
            self.buffer = deque(experiences, maxlen=self.capacity)


class PrioritizedReplayBuffer:
    """
    优先级经验回放缓冲区
    根据TD误差的优先级来采样经验
    """
    
    def __init__(self, capacity: int, alpha: float = 0.6, beta: float = 0.4, 
                 beta_increment: float = 0.001, seed: Optional[int] = None):
        """
        初始化优先级回放缓冲区
        Args:
            capacity: 缓冲区最大容量
            alpha: 优先级指数，控制优先级的使用程度
            beta: 重要性采样指数
            beta_increment: beta的增长速度
            seed: 随机种子
        """
        self.capacity = capacity
        self.alpha = alpha
        self.beta = beta
        self.beta_increment = beta_increment
        self.experience = Experience
        
        # 使用SumTree数据结构来高效地按优先级采样
        self.tree = SumTree(capacity)
        self.buffer = deque(maxlen=capacity)
        self.max_priority = 1.0
        
        if seed is not None:
            random.seed(seed)
            np.random.seed(seed)
    
    def push(self, state: np.ndarray, action: int, reward: float, 
             next_state: np.ndarray, done: bool) -> None:
        """添加经验到缓冲区，使用最大优先级"""
        experience = self.experience(state, action, reward, next_state, done)
        
        # 如果缓冲区未满，直接添加
        if len(self.buffer) < self.capacity:
            self.buffer.append(experience)
            self.tree.add(self.max_priority ** self.alpha)
        else:
            # 缓冲区已满，替换最旧的经验
            idx = len(self.buffer) % self.capacity
            self.buffer[idx] = experience
            self.tree.update(idx, self.max_priority ** self.alpha)
    
    def sample(self, batch_size: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, 
                                            torch.Tensor, torch.Tensor, torch.Tensor, np.ndarray]:
        """
        按优先级采样一批经验
        Returns:
            states, actions, rewards, next_states, dones, weights, indices
        """
        indices = []
        weights = []
        experiences = []
        
        # 将总优先级分成batch_size个区间
        priority_segment = self.tree.total() / batch_size
        
        # 更新beta
        self.beta = min(1.0, self.beta + self.beta_increment)
        
        for i in range(batch_size):
            # 在每个区间内随机采样
            a = priority_segment * i
            b = priority_segment * (i + 1)
            
            # 采样
            s = random.uniform(a, b)
            idx, priority = self.tree.get(s)
            
            # 计算重要性采样权重
            sampling_prob = priority / self.tree.total()
            weight = (len(self.buffer) * sampling_prob) ** (-self.beta)
            
            indices.append(idx)
            weights.append(weight)
            experiences.append(self.buffer[idx])
        
        # 归一化权重
        weights = np.array(weights)
        weights /= weights.max()
        
        # 转换为张量
        states = torch.FloatTensor([e.state for e in experiences])
        actions = torch.LongTensor([e.action for e in experiences])
        rewards = torch.FloatTensor([e.reward for e in experiences])
        next_states = torch.FloatTensor([e.next_state for e in experiences])
        dones = torch.BoolTensor([e.done for e in experiences])
        weights = torch.FloatTensor(weights)
        
        return states, actions, rewards, next_states, dones, weights, np.array(indices)
    
    def update_priorities(self, indices: np.ndarray, priorities: np.ndarray) -> None:
        """
        更新经验的优先级
        Args:
            indices: 经验索引
            priorities: 新的优先级（通常是TD误差）
        """
        for idx, priority in zip(indices, priorities):
            # 添加小的epsilon避免优先级为0
            priority = abs(priority) + 1e-6
            self.tree.update(idx, priority ** self.alpha)
            self.max_priority = max(self.max_priority, priority)
    
    def __len__(self) -> int:
        return len(self.buffer)


class SumTree:
    """
    SumTree数据结构
    用于高效的优先级采样
    """
    
    def __init__(self, capacity: int):
        self.capacity = capacity
        self.tree = np.zeros(2 * capacity - 1)
        self.data_pointer = 0
    
    def add(self, priority: float) -> None:
        """添加新的优先级"""
        tree_idx = self.data_pointer + self.capacity - 1
        self.update(tree_idx, priority)
        
        self.data_pointer += 1
        if self.data_pointer >= self.capacity:
            self.data_pointer = 0
    
    def update(self, tree_idx: int, priority: float) -> None:
        """更新指定位置的优先级"""
        change = priority - self.tree[tree_idx]
        self.tree[tree_idx] = priority
        
        # 向上传播变化
        while tree_idx != 0:
            tree_idx = (tree_idx - 1) // 2
            self.tree[tree_idx] += change
    
    def get(self, s: float) -> Tuple[int, float]:
        """根据累积和获取叶子节点"""
        parent_idx = 0
        
        while True:
            left_child_idx = 2 * parent_idx + 1
            right_child_idx = left_child_idx + 1
            
            # 如果到达叶子节点
            if left_child_idx >= len(self.tree):
                leaf_idx = parent_idx
                break
            else:
                if s <= self.tree[left_child_idx]:
                    parent_idx = left_child_idx
                else:
                    s -= self.tree[left_child_idx]
                    parent_idx = right_child_idx
        
        data_idx = leaf_idx - self.capacity + 1
        return data_idx, self.tree[leaf_idx]
    
    def total(self) -> float:
        """返回总优先级"""
        return self.tree[0]


class EpisodeBuffer:
    """
    回合缓冲区
    存储完整的回合数据，适用于策略梯度方法
    """
    
    def __init__(self):
        self.states = []
        self.actions = []
        self.rewards = []
        self.values = []
        self.log_probs = []
        self.dones = []
    
    def push(self, state: np.ndarray, action: int, reward: float, 
             value: float = None, log_prob: float = None, done: bool = False) -> None:
        """添加一步经验"""
        self.states.append(state)
        self.actions.append(action)
        self.rewards.append(reward)
        if value is not None:
            self.values.append(value)
        if log_prob is not None:
            self.log_probs.append(log_prob)
        self.dones.append(done)
    
    def get_returns(self, gamma: float = 0.99, normalize: bool = True) -> List[float]:
        """
        计算折扣回报
        Args:
            gamma: 折扣因子
            normalize: 是否归一化
        """
        returns = []
        R = 0
        
        for i in reversed(range(len(self.rewards))):
            R = self.rewards[i] + gamma * R * (1 - self.dones[i])
            returns.insert(0, R)
        
        if normalize and len(returns) > 1:
            returns = np.array(returns)
            returns = (returns - returns.mean()) / (returns.std() + 1e-8)
            returns = returns.tolist()
        
        return returns
    
    def get_advantages(self, values: List[float], gamma: float = 0.99, 
                      lam: float = 0.95) -> List[float]:
        """
        计算GAE优势函数
        Args:
            values: 状态价值
            gamma: 折扣因子
            lam: GAE参数
        """
        advantages = []
        gae = 0
        
        for i in reversed(range(len(self.rewards))):
            if i == len(self.rewards) - 1:
                next_value = 0
            else:
                next_value = values[i + 1]
            
            delta = self.rewards[i] + gamma * next_value * (1 - self.dones[i]) - values[i]
            gae = delta + gamma * lam * (1 - self.dones[i]) * gae
            advantages.insert(0, gae)
        
        return advantages
    
    def clear(self) -> None:
        """清空缓冲区"""
        self.states.clear()
        self.actions.clear()
        self.rewards.clear()
        self.values.clear()
        self.log_probs.clear()
        self.dones.clear()
    
    def __len__(self) -> int:
        return len(self.states)


class MultiAgentReplayBuffer:
    """
    多智能体回放缓冲区
    支持多个智能体的经验存储和采样
    """
    
    def __init__(self, capacity: int, num_agents: int, seed: Optional[int] = None):
        self.capacity = capacity
        self.num_agents = num_agents
        self.buffers = [ReplayBuffer(capacity, seed) for _ in range(num_agents)]
    
    def push(self, agent_id: int, state: np.ndarray, action: int, reward: float, 
             next_state: np.ndarray, done: bool) -> None:
        """为指定智能体添加经验"""
        self.buffers[agent_id].push(state, action, reward, next_state, done)
    
    def sample(self, agent_id: int, batch_size: int) -> Tuple[torch.Tensor, torch.Tensor, 
                                                            torch.Tensor, torch.Tensor, torch.Tensor]:
        """为指定智能体采样经验"""
        return self.buffers[agent_id].sample(batch_size)
    
    def sample_all(self, batch_size: int) -> List[Tuple[torch.Tensor, torch.Tensor, 
                                                      torch.Tensor, torch.Tensor, torch.Tensor]]:
        """为所有智能体采样经验"""
        return [buffer.sample(batch_size) for buffer in self.buffers if len(buffer) >= batch_size]
    
    def __len__(self) -> List[int]:
        return [len(buffer) for buffer in self.buffers]