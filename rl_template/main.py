"""
强化学习训练主程序
包含完整的训练流程示例
"""

import argparse
import os
import random
import numpy as np
import torch
import yaml
from datetime import datetime

from environment import CartPoleEnvironment, GymEnvironmentWrapper
from agent import DQNAgent, DoubleDQNAgent, DuelingDQNAgent, PrioritizedDQNAgent, NoisyDQNAgent
from trainer import RLTrainer


class Config:
    """配置类"""
    def __init__(self, config_path: str = None):
        # 默认配置
        self.env_name = "CartPole"  # 可以是 "CartPole" 或 Gym环境名称如 "CartPole-v1"
        self.agent_type = "DQN"  # DQN, DoubleDQN, DuelingDQN, PrioritizedDQN, NoisyDQN
        
        # 训练参数
        self.num_episodes = 2000
        self.max_steps_per_episode = 500
        self.target_reward = 195.0  # CartPole的目标奖励
        self.warmup_episodes = 50
        
        # 智能体参数
        self.lr = 1e-3
        self.gamma = 0.99
        self.epsilon = 1.0
        self.epsilon_min = 0.01
        self.epsilon_decay = 0.995
        self.buffer_size = 50000
        self.batch_size = 32
        self.target_update_freq = 100
        self.hidden_dims = [128, 128]
        
        # 优先级经验回放参数 (仅PrioritizedDQN使用)
        self.alpha = 0.6
        self.beta = 0.4
        
        # 训练器参数
        self.save_dir = "results"
        self.log_interval = 100
        self.eval_interval = 500
        self.save_interval = 1000
        self.max_no_improvement = 10
        
        # 其他参数
        self.device = "auto"  # auto, cpu, cuda
        self.seed = 42
        self.render = False
        self.verbose = True
        
        # 如果提供了配置文件，加载配置
        if config_path and os.path.exists(config_path):
            self.load_from_file(config_path)
    
    def load_from_file(self, config_path: str):
        """从YAML文件加载配置"""
        with open(config_path, 'r', encoding='utf-8') as f:
            config_dict = yaml.safe_load(f)
        
        for key, value in config_dict.items():
            if hasattr(self, key):
                setattr(self, key, value)
            else:
                print(f"警告: 未知配置项 {key}")
    
    def save_to_file(self, config_path: str):
        """保存配置到YAML文件"""
        config_dict = {key: getattr(self, key) for key in dir(self) 
                      if not key.startswith('_') and not callable(getattr(self, key))}
        
        with open(config_path, 'w', encoding='utf-8') as f:
            yaml.dump(config_dict, f, default_flow_style=False, allow_unicode=True)
    
    def __str__(self):
        """打印配置信息"""
        lines = ["配置参数:"]
        for key in sorted(dir(self)):
            if not key.startswith('_') and not callable(getattr(self, key)):
                lines.append(f"  {key}: {getattr(self, key)}")
        return "\n".join(lines)


def set_random_seeds(seed: int):
    """设置随机种子"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


def create_environment(env_name: str):
    """创建环境"""
    if env_name == "CartPole":
        return CartPoleEnvironment()
    else:
        try:
            return GymEnvironmentWrapper(env_name)
        except ImportError:
            print("警告: 未安装gym库，使用默认CartPole环境")
            return CartPoleEnvironment()
        except Exception as e:
            print(f"创建环境 {env_name} 失败: {e}")
            print("使用默认CartPole环境")
            return CartPoleEnvironment()


def create_agent(agent_type: str, config: Config, state_dim: int, action_dim: int):
    """创建智能体"""
    agent_kwargs = {
        'state_dim': state_dim,
        'action_dim': action_dim,
        'lr': config.lr,
        'gamma': config.gamma,
        'epsilon': config.epsilon,
        'epsilon_min': config.epsilon_min,
        'epsilon_decay': config.epsilon_decay,
        'buffer_size': config.buffer_size,
        'batch_size': config.batch_size,
        'target_update_freq': config.target_update_freq,
        'device': config.device,
        'seed': config.seed
    }
    
    if agent_type == "DQN":
        return DQNAgent(**agent_kwargs)
    elif agent_type == "DoubleDQN":
        return DoubleDQNAgent(**agent_kwargs)
    elif agent_type == "DuelingDQN":
        return DuelingDQNAgent(**agent_kwargs)
    elif agent_type == "PrioritizedDQN":
        agent_kwargs.update({'alpha': config.alpha, 'beta': config.beta})
        return PrioritizedDQNAgent(**agent_kwargs)
    elif agent_type == "NoisyDQN":
        return NoisyDQNAgent(**agent_kwargs)
    else:
        raise ValueError(f"未知的智能体类型: {agent_type}")


def main(config: Config):
    """主训练函数"""
    print("=" * 60)
    print("强化学习训练程序")
    print("=" * 60)
    print(config)
    print("=" * 60)
    
    # 设置随机种子
    set_random_seeds(config.seed)
    
    # 创建时间戳目录
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    save_dir = os.path.join(config.save_dir, f"{config.agent_type}_{config.env_name}_{timestamp}")
    os.makedirs(save_dir, exist_ok=True)
    
    # 保存配置
    config_save_path = os.path.join(save_dir, "config.yaml")
    config.save_to_file(config_save_path)
    print(f"配置已保存到: {config_save_path}")
    
    # 创建环境
    print(f"创建环境: {config.env_name}")
    env = create_environment(config.env_name)
    state_dim = env.get_state_dim()
    action_dim = env.get_action_dim()
    print(f"状态空间维度: {state_dim}")
    print(f"动作空间维度: {action_dim}")
    
    # 创建智能体
    print(f"创建智能体: {config.agent_type}")
    agent = create_agent(config.agent_type, config, state_dim, action_dim)
    print(f"网络参数数量: {sum(p.numel() for p in agent.q_network.parameters())}")
    
    # 创建训练器
    trainer = RLTrainer(
        agent=agent,
        env=env,
        save_dir=save_dir,
        log_interval=config.log_interval,
        eval_interval=config.eval_interval,
        save_interval=config.save_interval,
        max_no_improvement=config.max_no_improvement
    )
    
    # 开始训练
    print("开始训练...")
    training_history = trainer.train(
        num_episodes=config.num_episodes,
        max_steps_per_episode=config.max_steps_per_episode,
        target_reward=config.target_reward,
        warmup_episodes=config.warmup_episodes,
        render=config.render,
        verbose=config.verbose
    )
    
    # 生成训练报告和图表
    print("生成训练报告...")
    report_path = os.path.join(save_dir, "training_report.txt")
    report = trainer.create_training_report(report_path)
    
    print("生成训练曲线...")
    curves_path = os.path.join(save_dir, "training_curves.png")
    trainer.plot_training_curves(curves_path, show=False)
    
    eval_curves_path = os.path.join(save_dir, "evaluation_curve.png")
    trainer.plot_evaluation_curve(eval_curves_path, show=False)
    
    print("\n" + "=" * 60)
    print("训练完成!")
    print(f"结果保存在: {save_dir}")
    print("=" * 60)
    
    # 简单测试训练好的智能体
    print("\n运行测试回合...")
    test_episodes = 5
    test_rewards = []
    
    for i in range(test_episodes):
        state = env.reset()
        episode_reward = 0
        done = False
        step_count = 0
        
        while not done and step_count < config.max_steps_per_episode:
            action = agent.act(state, training=False)
            state, reward, done, _ = env.step(action)
            episode_reward += reward
            step_count += 1
        
        test_rewards.append(episode_reward)
        print(f"测试回合 {i+1}: 奖励 = {episode_reward:.2f}, 步数 = {step_count}")
    
    avg_test_reward = np.mean(test_rewards)
    print(f"\n测试结果: 平均奖励 = {avg_test_reward:.2f} ± {np.std(test_rewards):.2f}")
    
    return training_history, save_dir


def create_example_config():
    """创建示例配置文件"""
    config = Config()
    config_path = "example_config.yaml"
    config.save_to_file(config_path)
    print(f"示例配置文件已创建: {config_path}")
    return config_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="强化学习训练程序")
    parser.add_argument("--config", type=str, help="配置文件路径")
    parser.add_argument("--env", type=str, default="CartPole", help="环境名称")
    parser.add_argument("--agent", type=str, default="DQN", 
                       choices=["DQN", "DoubleDQN", "DuelingDQN", "PrioritizedDQN", "NoisyDQN"],
                       help="智能体类型")
    parser.add_argument("--episodes", type=int, default=2000, help="训练回合数")
    parser.add_argument("--seed", type=int, default=42, help="随机种子")
    parser.add_argument("--render", action="store_true", help="渲染环境")
    parser.add_argument("--create-config", action="store_true", help="创建示例配置文件")
    
    args = parser.parse_args()
    
    if args.create_config:
        create_example_config()
    else:
        # 加载配置
        config = Config(args.config)
        
        # 命令行参数覆盖配置文件
        if args.env != "CartPole":
            config.env_name = args.env
        if args.agent != "DQN":
            config.agent_type = args.agent
        if args.episodes != 2000:
            config.num_episodes = args.episodes
        if args.seed != 42:
            config.seed = args.seed
        if args.render:
            config.render = True
        
        # 运行训练
        try:
            main(config)
        except KeyboardInterrupt:
            print("\n训练被用户中断")
        except Exception as e:
            print(f"\n训练过程中发生错误: {e}")
            import traceback
            traceback.print_exc()