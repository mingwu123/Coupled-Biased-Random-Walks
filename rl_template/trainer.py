"""
强化学习训练器
包含训练循环、评估、日志记录和可视化功能
"""

import numpy as np
import matplotlib.pyplot as plt
import time
import os
from typing import Dict, List, Optional, Tuple, Any
from collections import deque
import json

from .environment import Environment
from .agent import DQNAgent


class RLTrainer:
    """
    强化学习训练器
    负责训练循环、性能评估和结果可视化
    """
    
    def __init__(self, 
                 agent: DQNAgent,
                 env: Environment,
                 save_dir: str = "models",
                 log_interval: int = 100,
                 eval_interval: int = 1000,
                 save_interval: int = 5000,
                 max_no_improvement: int = 10):
        """
        初始化训练器
        Args:
            agent: 智能体实例
            env: 环境实例
            save_dir: 模型保存目录
            log_interval: 日志记录间隔
            eval_interval: 评估间隔
            save_interval: 模型保存间隔
            max_no_improvement: 最大无改进轮数（早停）
        """
        self.agent = agent
        self.env = env
        self.save_dir = save_dir
        self.log_interval = log_interval
        self.eval_interval = eval_interval
        self.save_interval = save_interval
        self.max_no_improvement = max_no_improvement
        
        # 创建保存目录
        os.makedirs(save_dir, exist_ok=True)
        
        # 训练统计
        self.episode_rewards = []
        self.episode_lengths = []
        self.training_losses = []
        self.q_values = []
        self.eval_rewards = []
        self.eval_episodes = []
        
        # 最佳性能跟踪
        self.best_eval_reward = -float('inf')
        self.no_improvement_count = 0
        
        # 训练状态
        self.total_episodes = 0
        self.total_steps = 0
        self.start_time = None
        
        # 滑动窗口统计
        self.reward_window = deque(maxlen=100)
        self.length_window = deque(maxlen=100)
    
    def train(self, 
              num_episodes: int,
              max_steps_per_episode: int = 1000,
              target_reward: Optional[float] = None,
              warmup_episodes: int = 10,
              render: bool = False,
              verbose: bool = True) -> Dict[str, List[float]]:
        """
        执行训练
        Args:
            num_episodes: 训练回合数
            max_steps_per_episode: 每回合最大步数
            target_reward: 目标奖励（达到后停止训练）
            warmup_episodes: 预热回合数（收集初始经验）
            render: 是否渲染环境
            verbose: 是否打印详细信息
        Returns:
            训练历史数据
        """
        self.start_time = time.time()
        
        if verbose:
            print(f"开始训练 {num_episodes} 回合...")
            print(f"智能体类型: {type(self.agent).__name__}")
            print(f"环境: {type(self.env).__name__}")
            print(f"设备: {self.agent.device}")
            print("-" * 50)
        
        for episode in range(num_episodes):
            episode_reward, episode_length = self._train_episode(
                max_steps_per_episode, 
                render and episode % 100 == 0
            )
            
            # 记录统计信息
            self.episode_rewards.append(episode_reward)
            self.episode_lengths.append(episode_length)
            self.reward_window.append(episode_reward)
            self.length_window.append(episode_length)
            self.total_episodes += 1
            
            # 打印进度
            if verbose and episode % self.log_interval == 0:
                self._print_progress(episode, num_episodes)
            
            # 评估性能
            if episode % self.eval_interval == 0 and episode > warmup_episodes:
                eval_reward = self._evaluate(num_eval_episodes=5, render=False)
                self.eval_rewards.append(eval_reward)
                self.eval_episodes.append(episode)
                
                # 检查是否是最佳性能
                if eval_reward > self.best_eval_reward:
                    self.best_eval_reward = eval_reward
                    self.no_improvement_count = 0
                    self._save_best_model()
                    if verbose:
                        print(f"🎉 新的最佳性能! 评估奖励: {eval_reward:.2f}")
                else:
                    self.no_improvement_count += 1
                
                # 早停检查
                if self.no_improvement_count >= self.max_no_improvement:
                    if verbose:
                        print(f"连续 {self.max_no_improvement} 次评估无改进，提前停止训练")
                    break
            
            # 定期保存模型
            if episode % self.save_interval == 0 and episode > 0:
                self._save_checkpoint(episode)
            
            # 检查是否达到目标奖励
            if target_reward is not None and len(self.reward_window) > 0:
                avg_reward = np.mean(self.reward_window)
                if avg_reward >= target_reward:
                    if verbose:
                        print(f"🎯 达到目标奖励 {target_reward}! 当前平均奖励: {avg_reward:.2f}")
                    break
        
        # 训练结束
        total_time = time.time() - self.start_time
        if verbose:
            print(f"\n训练完成! 总时间: {total_time:.2f}秒")
            print(f"总回合数: {self.total_episodes}")
            print(f"总步数: {self.total_steps}")
            print(f"最佳评估奖励: {self.best_eval_reward:.2f}")
        
        # 保存最终模型和训练历史
        self._save_final_results()
        
        return self._get_training_history()
    
    def _train_episode(self, max_steps: int, render: bool = False) -> Tuple[float, int]:
        """训练单个回合"""
        state = self.env.reset()
        episode_reward = 0
        episode_length = 0
        
        for step in range(max_steps):
            if render:
                self.env.render()
            
            # 选择动作
            action = self.agent.act(state, training=True)
            
            # 执行动作
            next_state, reward, done, info = self.env.step(action)
            
            # 存储经验
            self.agent.remember(state, action, reward, next_state, done)
            
            # 训练网络
            if len(self.agent.memory) > self.agent.batch_size:
                train_info = self.agent.train()
                if train_info:
                    self.training_losses.append(train_info.get('loss', 0))
                    self.q_values.append(train_info.get('q_value', 0))
            
            episode_reward += reward
            episode_length += 1
            self.total_steps += 1
            state = next_state
            
            if done:
                break
        
        return episode_reward, episode_length
    
    def _evaluate(self, num_eval_episodes: int = 5, render: bool = False) -> float:
        """评估智能体性能"""
        eval_rewards = []
        
        for _ in range(num_eval_episodes):
            state = self.env.reset()
            episode_reward = 0
            done = False
            
            while not done:
                if render:
                    self.env.render()
                
                action = self.agent.act(state, training=False)
                state, reward, done, _ = self.env.step(action)
                episode_reward += reward
            
            eval_rewards.append(episode_reward)
        
        return np.mean(eval_rewards)
    
    def _print_progress(self, episode: int, num_episodes: int) -> None:
        """打印训练进度"""
        if len(self.reward_window) == 0:
            return
        
        avg_reward = np.mean(self.reward_window)
        avg_length = np.mean(self.length_window)
        progress = (episode + 1) / num_episodes * 100
        
        # 计算训练速度
        if self.start_time is not None:
            elapsed_time = time.time() - self.start_time
            episodes_per_sec = episode / elapsed_time if elapsed_time > 0 else 0
        else:
            episodes_per_sec = 0
        
        print(f"回合 {episode+1}/{num_episodes} ({progress:.1f}%) | "
              f"平均奖励: {avg_reward:.2f} | "
              f"平均长度: {avg_length:.1f} | "
              f"探索率: {self.agent.epsilon:.3f} | "
              f"速度: {episodes_per_sec:.1f} ep/s")
    
    def _save_best_model(self) -> None:
        """保存最佳模型"""
        best_model_path = os.path.join(self.save_dir, "best_model.pth")
        self.agent.save(best_model_path)
    
    def _save_checkpoint(self, episode: int) -> None:
        """保存训练检查点"""
        checkpoint_path = os.path.join(self.save_dir, f"checkpoint_episode_{episode}.pth")
        self.agent.save(checkpoint_path)
        print(f"已保存检查点: {checkpoint_path}")
    
    def _save_final_results(self) -> None:
        """保存最终结果"""
        # 保存最终模型
        final_model_path = os.path.join(self.save_dir, "final_model.pth")
        self.agent.save(final_model_path)
        
        # 保存训练历史
        history = self._get_training_history()
        history_path = os.path.join(self.save_dir, "training_history.json")
        
        # 转换numpy数组为列表以便JSON序列化
        serializable_history = {}
        for key, value in history.items():
            if isinstance(value, (list, np.ndarray)):
                serializable_history[key] = [float(x) for x in value]
            else:
                serializable_history[key] = value
        
        with open(history_path, 'w', encoding='utf-8') as f:
            json.dump(serializable_history, f, indent=2, ensure_ascii=False)
        
        print(f"训练历史已保存到: {history_path}")
    
    def _get_training_history(self) -> Dict[str, List[float]]:
        """获取训练历史数据"""
        return {
            'episode_rewards': self.episode_rewards,
            'episode_lengths': self.episode_lengths,
            'training_losses': self.training_losses,
            'q_values': self.q_values,
            'eval_rewards': self.eval_rewards,
            'eval_episodes': self.eval_episodes,
            'best_eval_reward': self.best_eval_reward,
            'total_episodes': self.total_episodes,
            'total_steps': self.total_steps
        }
    
    def plot_training_curves(self, save_path: Optional[str] = None, show: bool = True) -> None:
        """
        绘制训练曲线
        Args:
            save_path: 保存路径
            show: 是否显示图像
        """
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        fig.suptitle('训练曲线', fontsize=16)
        
        # 奖励曲线
        if self.episode_rewards:
            axes[0, 0].plot(self.episode_rewards, alpha=0.3, label='单回合奖励')
            
            # 计算滑动平均
            window_size = min(100, len(self.episode_rewards) // 10)
            if window_size > 1:
                moving_avg = np.convolve(
                    self.episode_rewards, 
                    np.ones(window_size)/window_size, 
                    mode='valid'
                )
                axes[0, 0].plot(range(window_size-1, len(self.episode_rewards)), 
                               moving_avg, label=f'{window_size}回合滑动平均')
            
            axes[0, 0].set_xlabel('回合数')
            axes[0, 0].set_ylabel('奖励')
            axes[0, 0].set_title('训练奖励')
            axes[0, 0].legend()
            axes[0, 0].grid(True)
        
        # 回合长度
        if self.episode_lengths:
            axes[0, 1].plot(self.episode_lengths, alpha=0.6)
            axes[0, 1].set_xlabel('回合数')
            axes[0, 1].set_ylabel('步数')
            axes[0, 1].set_title('回合长度')
            axes[0, 1].grid(True)
        
        # 损失函数
        if self.training_losses:
            axes[1, 0].plot(self.training_losses, alpha=0.6)
            axes[1, 0].set_xlabel('训练步数')
            axes[1, 0].set_ylabel('损失')
            axes[1, 0].set_title('训练损失')
            axes[1, 0].grid(True)
        
        # Q值
        if self.q_values:
            axes[1, 1].plot(self.q_values, alpha=0.6)
            axes[1, 1].set_xlabel('训练步数')
            axes[1, 1].set_ylabel('平均Q值')
            axes[1, 1].set_title('Q值变化')
            axes[1, 1].grid(True)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"训练曲线已保存到: {save_path}")
        
        if show:
            plt.show()
        else:
            plt.close()
    
    def plot_evaluation_curve(self, save_path: Optional[str] = None, show: bool = True) -> None:
        """
        绘制评估曲线
        Args:
            save_path: 保存路径
            show: 是否显示图像
        """
        if not self.eval_rewards:
            print("没有评估数据可绘制")
            return
        
        plt.figure(figsize=(10, 6))
        plt.plot(self.eval_episodes, self.eval_rewards, 'o-', linewidth=2, markersize=6)
        plt.axhline(y=self.best_eval_reward, color='r', linestyle='--', 
                   label=f'最佳性能: {self.best_eval_reward:.2f}')
        plt.xlabel('训练回合数')
        plt.ylabel('评估奖励')
        plt.title('评估性能变化')
        plt.legend()
        plt.grid(True)
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"评估曲线已保存到: {save_path}")
        
        if show:
            plt.show()
        else:
            plt.close()
    
    def create_training_report(self, save_path: Optional[str] = None) -> str:
        """
        创建训练报告
        Args:
            save_path: 保存路径
        Returns:
            报告文本
        """
        report_lines = [
            "=" * 60,
            "强化学习训练报告",
            "=" * 60,
            "",
            f"智能体类型: {type(self.agent).__name__}",
            f"环境类型: {type(self.env).__name__}",
            f"设备: {self.agent.device}",
            "",
            "训练统计:",
            f"  总回合数: {self.total_episodes}",
            f"  总步数: {self.total_steps}",
            f"  训练时长: {(time.time() - self.start_time) / 60:.2f} 分钟" if self.start_time else "  训练时长: 未知",
            "",
            "性能指标:",
        ]
        
        if self.episode_rewards:
            final_avg = np.mean(self.episode_rewards[-100:]) if len(self.episode_rewards) >= 100 else np.mean(self.episode_rewards)
            report_lines.extend([
                f"  最终平均奖励 (最后100回合): {final_avg:.2f}",
                f"  最高单回合奖励: {max(self.episode_rewards):.2f}",
                f"  最低单回合奖励: {min(self.episode_rewards):.2f}",
            ])
        
        if self.eval_rewards:
            report_lines.extend([
                f"  最佳评估奖励: {self.best_eval_reward:.2f}",
                f"  最终评估奖励: {self.eval_rewards[-1]:.2f}",
            ])
        
        report_lines.extend([
            "",
            "超参数:",
            f"  学习率: {self.agent.lr}",
            f"  折扣因子: {self.agent.gamma}",
            f"  批次大小: {self.agent.batch_size}",
            f"  缓冲区大小: {len(self.agent.memory) if hasattr(self.agent.memory, '__len__') else '未知'}",
            f"  目标网络更新频率: {self.agent.target_update_freq}",
            "",
            "=" * 60
        ])
        
        report_text = "\n".join(report_lines)
        
        if save_path:
            with open(save_path, 'w', encoding='utf-8') as f:
                f.write(report_text)
            print(f"训练报告已保存到: {save_path}")
        
        return report_text
    
    def load_training_history(self, history_path: str) -> None:
        """
        加载训练历史
        Args:
            history_path: 历史文件路径
        """
        with open(history_path, 'r', encoding='utf-8') as f:
            history = json.load(f)
        
        self.episode_rewards = history.get('episode_rewards', [])
        self.episode_lengths = history.get('episode_lengths', [])
        self.training_losses = history.get('training_losses', [])
        self.q_values = history.get('q_values', [])
        self.eval_rewards = history.get('eval_rewards', [])
        self.eval_episodes = history.get('eval_episodes', [])
        self.best_eval_reward = history.get('best_eval_reward', -float('inf'))
        self.total_episodes = history.get('total_episodes', 0)
        self.total_steps = history.get('total_steps', 0)
        
        print(f"训练历史已从 {history_path} 加载")