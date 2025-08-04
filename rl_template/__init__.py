"""
强化学习模板包
提供完整的DQN算法实现和训练框架
"""

__version__ = "1.0.0"
__author__ = "RL Template"

# 导入主要组件
from .environment import (
    Environment,
    CartPoleEnvironment,
    GymEnvironmentWrapper
)

from .network import (
    DQNNetwork,
    DuelingDQNNetwork,
    ConvDQNNetwork,
    NoisyDQNNetwork
)

from .replay_buffer import (
    ReplayBuffer,
    PrioritizedReplayBuffer,
    EpisodeBuffer,
    MultiAgentReplayBuffer
)

from .agent import (
    DQNAgent,
    DoubleDQNAgent,
    DuelingDQNAgent,
    PrioritizedDQNAgent,
    NoisyDQNAgent
)

from .trainer import RLTrainer

__all__ = [
    # 环境
    'Environment',
    'CartPoleEnvironment', 
    'GymEnvironmentWrapper',
    
    # 网络
    'DQNNetwork',
    'DuelingDQNNetwork',
    'ConvDQNNetwork', 
    'NoisyDQNNetwork',
    
    # 缓冲区
    'ReplayBuffer',
    'PrioritizedReplayBuffer',
    'EpisodeBuffer',
    'MultiAgentReplayBuffer',
    
    # 智能体
    'DQNAgent',
    'DoubleDQNAgent',
    'DuelingDQNAgent', 
    'PrioritizedDQNAgent',
    'NoisyDQNAgent',
    
    # 训练器
    'RLTrainer'
]