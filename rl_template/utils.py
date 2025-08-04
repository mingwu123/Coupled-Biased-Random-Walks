"""
实用工具模块
包含强化学习中常用的辅助函数
"""

import numpy as np
import torch
import matplotlib.pyplot as plt
import seaborn as sns
from typing import List, Tuple, Optional, Union
import time
import os
import json
from collections import deque
import random


def set_global_seeds(seed: int) -> None:
    """
    设置全局随机种子
    Args:
        seed: 随机种子
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def get_device(device: str = 'auto') -> torch.device:
    """
    获取计算设备
    Args:
        device: 设备类型 ('auto', 'cpu', 'cuda')
    Returns:
        torch.device 对象
    """
    if device == 'auto':
        return torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    else:
        return torch.device(device)


def count_parameters(model: torch.nn.Module) -> int:
    """
    计算模型参数数量
    Args:
        model: PyTorch模型
    Returns:
        总参数数量
    """
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def soft_update(target_net: torch.nn.Module, main_net: torch.nn.Module, tau: float) -> None:
    """
    软更新目标网络
    Args:
        target_net: 目标网络
        main_net: 主网络
        tau: 更新系数 (0 < tau < 1)
    """
    for target_param, main_param in zip(target_net.parameters(), main_net.parameters()):
        target_param.data.copy_(tau * main_param.data + (1.0 - tau) * target_param.data)


def linear_schedule(initial_value: float, final_value: float, 
                   current_step: int, total_steps: int) -> float:
    """
    线性调度函数
    Args:
        initial_value: 初始值
        final_value: 最终值
        current_step: 当前步数
        total_steps: 总步数
    Returns:
        当前值
    """
    fraction = min(current_step / total_steps, 1.0)
    return initial_value + fraction * (final_value - initial_value)


def exponential_schedule(initial_value: float, decay_rate: float, step: int) -> float:
    """
    指数衰减调度函数
    Args:
        initial_value: 初始值
        decay_rate: 衰减率
        step: 当前步数
    Returns:
        当前值
    """
    return initial_value * (decay_rate ** step)


def cosine_schedule(initial_value: float, final_value: float,
                   current_step: int, total_steps: int) -> float:
    """
    余弦调度函数
    Args:
        initial_value: 初始值
        final_value: 最终值
        current_step: 当前步数
        total_steps: 总步数
    Returns:
        当前值
    """
    fraction = min(current_step / total_steps, 1.0)
    cosine_factor = 0.5 * (1 + np.cos(np.pi * fraction))
    return final_value + (initial_value - final_value) * cosine_factor


class MovingAverage:
    """滑动平均计算器"""
    
    def __init__(self, window_size: int = 100):
        self.window_size = window_size
        self.values = deque(maxlen=window_size)
    
    def update(self, value: float) -> float:
        """更新并返回滑动平均值"""
        self.values.append(value)
        return self.get_average()
    
    def get_average(self) -> float:
        """获取当前滑动平均值"""
        return np.mean(self.values) if self.values else 0.0
    
    def reset(self) -> None:
        """重置"""
        self.values.clear()


class EpsilonScheduler:
    """探索率调度器"""
    
    def __init__(self, initial_epsilon: float = 1.0, final_epsilon: float = 0.01,
                 decay_steps: int = 10000, schedule_type: str = 'linear'):
        """
        初始化探索率调度器
        Args:
            initial_epsilon: 初始探索率
            final_epsilon: 最终探索率
            decay_steps: 衰减步数
            schedule_type: 调度类型 ('linear', 'exponential', 'cosine')
        """
        self.initial_epsilon = initial_epsilon
        self.final_epsilon = final_epsilon
        self.decay_steps = decay_steps
        self.schedule_type = schedule_type
        self.current_step = 0
    
    def get_epsilon(self) -> float:
        """获取当前探索率"""
        if self.schedule_type == 'linear':
            return linear_schedule(self.initial_epsilon, self.final_epsilon,
                                 self.current_step, self.decay_steps)
        elif self.schedule_type == 'exponential':
            decay_rate = (self.final_epsilon / self.initial_epsilon) ** (1.0 / self.decay_steps)
            return max(self.final_epsilon, 
                      exponential_schedule(self.initial_epsilon, decay_rate, self.current_step))
        elif self.schedule_type == 'cosine':
            return cosine_schedule(self.initial_epsilon, self.final_epsilon,
                                 self.current_step, self.decay_steps)
        else:
            raise ValueError(f"未知的调度类型: {self.schedule_type}")
    
    def step(self) -> float:
        """步进并返回当前探索率"""
        epsilon = self.get_epsilon()
        self.current_step += 1
        return epsilon


class RewardNormalizer:
    """奖励标准化器"""
    
    def __init__(self, clip_range: Optional[Tuple[float, float]] = None):
        """
        初始化奖励标准化器
        Args:
            clip_range: 裁剪范围，例如 (-10, 10)
        """
        self.clip_range = clip_range
        self.mean = 0.0
        self.std = 1.0
        self.count = 0
        self.sum_rewards = 0.0
        self.sum_squared_rewards = 0.0
    
    def update(self, reward: float) -> float:
        """更新统计信息并返回标准化奖励"""
        self.count += 1
        self.sum_rewards += reward
        self.sum_squared_rewards += reward ** 2
        
        # 更新均值和标准差
        self.mean = self.sum_rewards / self.count
        variance = (self.sum_squared_rewards / self.count) - (self.mean ** 2)
        self.std = np.sqrt(max(variance, 1e-8))
        
        # 标准化
        normalized_reward = (reward - self.mean) / self.std
        
        # 裁剪
        if self.clip_range is not None:
            normalized_reward = np.clip(normalized_reward, 
                                      self.clip_range[0], self.clip_range[1])
        
        return normalized_reward
    
    def normalize(self, reward: float) -> float:
        """仅标准化（不更新统计信息）"""
        normalized_reward = (reward - self.mean) / self.std
        if self.clip_range is not None:
            normalized_reward = np.clip(normalized_reward,
                                      self.clip_range[0], self.clip_range[1])
        return normalized_reward


class Timer:
    """计时器工具"""
    
    def __init__(self):
        self.start_time = None
        self.total_time = 0.0
        self.lap_times = []
    
    def start(self) -> None:
        """开始计时"""
        self.start_time = time.time()
    
    def lap(self) -> float:
        """记录一个分段时间"""
        if self.start_time is None:
            raise RuntimeError("计时器未启动")
        
        lap_time = time.time() - self.start_time
        self.lap_times.append(lap_time)
        return lap_time
    
    def stop(self) -> float:
        """停止计时并返回总时间"""
        if self.start_time is None:
            raise RuntimeError("计时器未启动")
        
        self.total_time = time.time() - self.start_time
        self.start_time = None
        return self.total_time
    
    def reset(self) -> None:
        """重置计时器"""
        self.start_time = None
        self.total_time = 0.0
        self.lap_times.clear()


def plot_learning_curves(rewards: List[float], losses: List[float] = None,
                        q_values: List[float] = None, save_path: str = None,
                        show: bool = True, window_size: int = 100) -> None:
    """
    绘制学习曲线
    Args:
        rewards: 奖励列表
        losses: 损失列表
        q_values: Q值列表
        save_path: 保存路径
        show: 是否显示
        window_size: 滑动窗口大小
    """
    fig_size = (15, 5) if losses is None and q_values is None else (15, 10)
    n_plots = 1 + (losses is not None) + (q_values is not None)
    
    if n_plots == 1:
        fig, ax = plt.subplots(1, 1, figsize=fig_size)
        axes = [ax]
    else:
        fig, axes = plt.subplots(n_plots, 1, figsize=fig_size)
    
    # 绘制奖励曲线
    plot_idx = 0
    axes[plot_idx].plot(rewards, alpha=0.3, label='原始奖励')
    
    # 滑动平均
    if len(rewards) >= window_size:
        moving_avg = np.convolve(rewards, np.ones(window_size)/window_size, mode='valid')
        axes[plot_idx].plot(range(window_size-1, len(rewards)), moving_avg, 
                          label=f'{window_size}回合滑动平均', linewidth=2)
    
    axes[plot_idx].set_xlabel('回合数')
    axes[plot_idx].set_ylabel('奖励')
    axes[plot_idx].set_title('训练奖励')
    axes[plot_idx].legend()
    axes[plot_idx].grid(True)
    
    # 绘制损失曲线
    if losses is not None:
        plot_idx += 1
        axes[plot_idx].plot(losses, alpha=0.7)
        axes[plot_idx].set_xlabel('训练步数')
        axes[plot_idx].set_ylabel('损失')
        axes[plot_idx].set_title('训练损失')
        axes[plot_idx].grid(True)
    
    # 绘制Q值曲线
    if q_values is not None:
        plot_idx += 1
        axes[plot_idx].plot(q_values, alpha=0.7)
        axes[plot_idx].set_xlabel('训练步数')
        axes[plot_idx].set_ylabel('平均Q值')
        axes[plot_idx].set_title('Q值变化')
        axes[plot_idx].grid(True)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"学习曲线已保存到: {save_path}")
    
    if show:
        plt.show()
    else:
        plt.close()


def save_experiment_results(results: dict, save_dir: str, 
                          experiment_name: str = None) -> str:
    """
    保存实验结果
    Args:
        results: 结果字典
        save_dir: 保存目录
        experiment_name: 实验名称
    Returns:
        保存路径
    """
    os.makedirs(save_dir, exist_ok=True)
    
    if experiment_name is None:
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        experiment_name = f"experiment_{timestamp}"
    
    # 保存为JSON
    json_path = os.path.join(save_dir, f"{experiment_name}.json")
    
    # 转换numpy数组为列表
    serializable_results = {}
    for key, value in results.items():
        if isinstance(value, np.ndarray):
            serializable_results[key] = value.tolist()
        elif isinstance(value, (list, dict, str, int, float, bool, type(None))):
            serializable_results[key] = value
        else:
            serializable_results[key] = str(value)
    
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(serializable_results, f, indent=2, ensure_ascii=False)
    
    print(f"实验结果已保存到: {json_path}")
    return json_path


def load_experiment_results(file_path: str) -> dict:
    """
    加载实验结果
    Args:
        file_path: 文件路径
    Returns:
        结果字典
    """
    with open(file_path, 'r', encoding='utf-8') as f:
        results = json.load(f)
    
    # 转换列表为numpy数组（如果需要）
    for key, value in results.items():
        if isinstance(value, list) and all(isinstance(x, (int, float)) for x in value):
            results[key] = np.array(value)
    
    return results


def compare_algorithms(results_dict: dict, metric: str = 'episode_rewards',
                      save_path: str = None, show: bool = True) -> None:
    """
    比较不同算法的性能
    Args:
        results_dict: 算法名称到结果的映射
        metric: 比较的指标
        save_path: 保存路径
        show: 是否显示
    """
    plt.figure(figsize=(12, 8))
    
    colors = plt.cm.Set1(np.linspace(0, 1, len(results_dict)))
    
    for (algorithm, results), color in zip(results_dict.items(), colors):
        if metric in results:
            values = results[metric]
            episodes = range(len(values))
            
            # 原始曲线
            plt.plot(episodes, values, alpha=0.3, color=color)
            
            # 滑动平均
            window_size = min(100, len(values) // 10)
            if window_size > 1:
                moving_avg = np.convolve(values, np.ones(window_size)/window_size, mode='valid')
                plt.plot(range(window_size-1, len(values)), moving_avg, 
                        label=algorithm, linewidth=2, color=color)
            else:
                plt.plot(episodes, values, label=algorithm, linewidth=2, color=color)
    
    plt.xlabel('回合数')
    plt.ylabel(metric.replace('_', ' ').title())
    plt.title(f'算法性能比较 - {metric.replace("_", " ").title()}')
    plt.legend()
    plt.grid(True)
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"比较图已保存到: {save_path}")
    
    if show:
        plt.show()
    else:
        plt.close()


def create_heatmap(data: np.ndarray, labels: List[str] = None,
                  title: str = "热力图", save_path: str = None,
                  show: bool = True) -> None:
    """
    创建热力图
    Args:
        data: 2D数据数组
        labels: 标签列表
        title: 图标题
        save_path: 保存路径
        show: 是否显示
    """
    plt.figure(figsize=(10, 8))
    
    sns.heatmap(data, annot=True, cmap='viridis', fmt='.2f',
                xticklabels=labels, yticklabels=labels)
    
    plt.title(title)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"热力图已保存到: {save_path}")
    
    if show:
        plt.show()
    else:
        plt.close()


def print_system_info() -> None:
    """打印系统信息"""
    print("系统信息:")
    print(f"  Python版本: {torch.__version__}")
    print(f"  PyTorch版本: {torch.__version__}")
    print(f"  CUDA可用: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"  GPU数量: {torch.cuda.device_count()}")
        print(f"  当前GPU: {torch.cuda.current_device()}")
        print(f"  GPU名称: {torch.cuda.get_device_name()}")
    print(f"  NumPy版本: {np.__version__}")


class ExperimentLogger:
    """实验日志记录器"""
    
    def __init__(self, log_dir: str = "logs"):
        self.log_dir = log_dir
        os.makedirs(log_dir, exist_ok=True)
        
        self.log_file = os.path.join(log_dir, f"experiment_{time.strftime('%Y%m%d_%H%M%S')}.log")
        
    def log(self, message: str, level: str = "INFO") -> None:
        """记录日志"""
        timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
        log_message = f"[{timestamp}] [{level}] {message}"
        
        print(log_message)
        
        with open(self.log_file, 'a', encoding='utf-8') as f:
            f.write(log_message + '\n')
    
    def info(self, message: str) -> None:
        """记录信息日志"""
        self.log(message, "INFO")
    
    def warning(self, message: str) -> None:
        """记录警告日志"""
        self.log(message, "WARNING")
    
    def error(self, message: str) -> None:
        """记录错误日志"""
        self.log(message, "ERROR")