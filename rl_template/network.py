"""
深度Q网络(DQN)的神经网络实现
包含标准的全连接网络和卷积网络
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import List, Tuple


class DQNNetwork(nn.Module):
    """
    深度Q网络 - 全连接版本
    适用于低维状态空间（如CartPole）
    """
    
    def __init__(self, state_dim: int, action_dim: int, hidden_dims: List[int] = [128, 128]):
        """
        初始化DQN网络
        Args:
            state_dim: 状态空间维度
            action_dim: 动作空间维度
            hidden_dims: 隐藏层维度列表
        """
        super(DQNNetwork, self).__init__()
        
        self.state_dim = state_dim
        self.action_dim = action_dim
        
        # 构建网络层
        layers = []
        input_dim = state_dim
        
        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(input_dim, hidden_dim))
            layers.append(nn.ReLU())
            input_dim = hidden_dim
        
        # 输出层
        layers.append(nn.Linear(input_dim, action_dim))
        
        self.network = nn.Sequential(*layers)
        
        # 初始化权重
        self.apply(self._init_weights)
    
    def _init_weights(self, module):
        """初始化网络权重"""
        if isinstance(module, nn.Linear):
            torch.nn.init.xavier_uniform_(module.weight)
            module.bias.data.fill_(0.01)
    
    def forward(self, state: torch.Tensor) -> torch.Tensor:
        """
        前向传播
        Args:
            state: 状态张量 [batch_size, state_dim]
        Returns:
            Q值 [batch_size, action_dim]
        """
        return self.network(state)


class DuelingDQNNetwork(nn.Module):
    """
    Dueling DQN网络
    分别估计状态价值和动作优势
    """
    
    def __init__(self, state_dim: int, action_dim: int, hidden_dims: List[int] = [128, 128]):
        super(DuelingDQNNetwork, self).__init__()
        
        self.state_dim = state_dim
        self.action_dim = action_dim
        
        # 共享特征提取器
        feature_layers = []
        input_dim = state_dim
        
        for hidden_dim in hidden_dims[:-1]:
            feature_layers.append(nn.Linear(input_dim, hidden_dim))
            feature_layers.append(nn.ReLU())
            input_dim = hidden_dim
        
        self.feature_extractor = nn.Sequential(*feature_layers)
        
        # 状态价值流
        self.value_stream = nn.Sequential(
            nn.Linear(input_dim, hidden_dims[-1]),
            nn.ReLU(),
            nn.Linear(hidden_dims[-1], 1)
        )
        
        # 动作优势流
        self.advantage_stream = nn.Sequential(
            nn.Linear(input_dim, hidden_dims[-1]),
            nn.ReLU(),
            nn.Linear(hidden_dims[-1], action_dim)
        )
        
        self.apply(self._init_weights)
    
    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.xavier_uniform_(module.weight)
            module.bias.data.fill_(0.01)
    
    def forward(self, state: torch.Tensor) -> torch.Tensor:
        """
        Dueling DQN前向传播
        Q(s,a) = V(s) + A(s,a) - mean(A(s,a))
        """
        features = self.feature_extractor(state)
        
        # 计算状态价值
        value = self.value_stream(features)
        
        # 计算动作优势
        advantage = self.advantage_stream(features)
        
        # 合并：Q = V + A - mean(A)
        q_values = value + advantage - advantage.mean(dim=1, keepdim=True)
        
        return q_values


class ConvDQNNetwork(nn.Module):
    """
    卷积DQN网络
    适用于图像输入（如Atari游戏）
    """
    
    def __init__(self, input_channels: int, action_dim: int, input_height: int = 84, input_width: int = 84):
        super(ConvDQNNetwork, self).__init__()
        
        self.input_channels = input_channels
        self.action_dim = action_dim
        
        # 卷积层
        self.conv_layers = nn.Sequential(
            nn.Conv2d(input_channels, 32, kernel_size=8, stride=4),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=4, stride=2),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=1),
            nn.ReLU()
        )
        
        # 计算卷积后的特征维度
        conv_out_size = self._get_conv_out_size(input_height, input_width)
        
        # 全连接层
        self.fc_layers = nn.Sequential(
            nn.Linear(conv_out_size, 512),
            nn.ReLU(),
            nn.Linear(512, action_dim)
        )
        
        self.apply(self._init_weights)
    
    def _get_conv_out_size(self, h: int, w: int) -> int:
        """计算卷积层输出尺寸"""
        dummy_input = torch.zeros(1, self.input_channels, h, w)
        conv_out = self.conv_layers(dummy_input)
        return int(np.prod(conv_out.size()))
    
    def _init_weights(self, module):
        if isinstance(module, (nn.Linear, nn.Conv2d)):
            torch.nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                module.bias.data.fill_(0.01)
    
    def forward(self, state: torch.Tensor) -> torch.Tensor:
        """
        前向传播
        Args:
            state: 图像状态 [batch_size, channels, height, width]
        Returns:
            Q值 [batch_size, action_dim]
        """
        # 卷积特征提取
        conv_out = self.conv_layers(state)
        conv_out = conv_out.view(conv_out.size(0), -1)  # 展平
        
        # 全连接层
        q_values = self.fc_layers(conv_out)
        
        return q_values


class NoiseNetwork(nn.Module):
    """
    带噪声的线性层
    用于NoisyNet DQN
    """
    
    def __init__(self, input_dim: int, output_dim: int, std_init: float = 0.5):
        super(NoiseNetwork, self).__init__()
        
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.std_init = std_init
        
        # 权重参数
        self.weight_mu = nn.Parameter(torch.empty(output_dim, input_dim))
        self.weight_sigma = nn.Parameter(torch.empty(output_dim, input_dim))
        
        # 偏置参数
        self.bias_mu = nn.Parameter(torch.empty(output_dim))
        self.bias_sigma = nn.Parameter(torch.empty(output_dim))
        
        # 噪声缓存
        self.register_buffer('weight_epsilon', torch.empty(output_dim, input_dim))
        self.register_buffer('bias_epsilon', torch.empty(output_dim))
        
        self.reset_parameters()
        self.reset_noise()
    
    def reset_parameters(self):
        """初始化参数"""
        mu_range = 1 / np.sqrt(self.input_dim)
        self.weight_mu.data.uniform_(-mu_range, mu_range)
        self.weight_sigma.data.fill_(self.std_init / np.sqrt(self.input_dim))
        
        self.bias_mu.data.uniform_(-mu_range, mu_range)
        self.bias_sigma.data.fill_(self.std_init / np.sqrt(self.output_dim))
    
    def reset_noise(self):
        """重置噪声"""
        epsilon_in = self._scale_noise(self.input_dim)
        epsilon_out = self._scale_noise(self.output_dim)
        
        self.weight_epsilon.copy_(epsilon_out.ger(epsilon_in))
        self.bias_epsilon.copy_(epsilon_out)
    
    def _scale_noise(self, size: int) -> torch.Tensor:
        """生成缩放噪声"""
        x = torch.randn(size, device=self.weight_mu.device)
        return x.sign().mul_(x.abs().sqrt_())
    
    def forward(self, input: torch.Tensor) -> torch.Tensor:
        """前向传播"""
        if self.training:
            weight = self.weight_mu + self.weight_sigma * self.weight_epsilon
            bias = self.bias_mu + self.bias_sigma * self.bias_epsilon
        else:
            weight = self.weight_mu
            bias = self.bias_mu
        
        return F.linear(input, weight, bias)


class NoisyDQNNetwork(nn.Module):
    """
    NoisyNet DQN
    在网络中加入参数噪声来进行探索
    """
    
    def __init__(self, state_dim: int, action_dim: int, hidden_dims: List[int] = [128, 128]):
        super(NoisyDQNNetwork, self).__init__()
        
        self.state_dim = state_dim
        self.action_dim = action_dim
        
        # 普通层
        layers = []
        input_dim = state_dim
        
        for i, hidden_dim in enumerate(hidden_dims[:-1]):
            layers.append(nn.Linear(input_dim, hidden_dim))
            layers.append(nn.ReLU())
            input_dim = hidden_dim
        
        self.features = nn.Sequential(*layers)
        
        # 噪声层
        self.noisy_layer1 = NoiseNetwork(input_dim, hidden_dims[-1])
        self.noisy_layer2 = NoiseNetwork(hidden_dims[-1], action_dim)
    
    def forward(self, state: torch.Tensor) -> torch.Tensor:
        """前向传播"""
        features = self.features(state)
        x = F.relu(self.noisy_layer1(features))
        q_values = self.noisy_layer2(x)
        return q_values
    
    def reset_noise(self):
        """重置噪声"""
        self.noisy_layer1.reset_noise()
        self.noisy_layer2.reset_noise()