# 强化学习模板 (Reinforcement Learning Template)

这是一个完整的深度强化学习模板，基于深度Q网络(DQN)算法实现，包含多种改进版本和完整的训练框架。

## 🚀 特性

### 智能体算法
- **DQN**: 标准深度Q网络
- **Double DQN**: 减少过估计偏差
- **Dueling DQN**: 分离状态价值和动作优势
- **Prioritized DQN**: 优先级经验回放
- **Noisy DQN**: 参数噪声探索

### 网络架构
- 全连接网络 (适用于低维状态)
- 卷积网络 (适用于图像输入)
- Dueling架构
- NoisyNet架构

### 环境支持
- 内置CartPole环境
- OpenAI Gym环境包装器
- 自定义环境接口

### 训练功能
- 完整的训练循环
- 性能评估和早停
- 训练曲线可视化
- 模型保存和加载
- 配置文件管理
- 详细的训练报告

## 📦 安装

1. 克隆或下载模板代码
2. 安装依赖:
```bash
pip install -r requirements.txt
```

3. (可选) 安装Gym环境:
```bash
pip install gymnasium  # 新版本
# 或
pip install gym  # 经典版本
```

## 🔥 快速开始

### 基础训练

```python
from rl_template import DQNAgent, CartPoleEnvironment, RLTrainer

# 创建环境
env = CartPoleEnvironment()

# 创建智能体
agent = DQNAgent(
    state_dim=env.get_state_dim(),
    action_dim=env.get_action_dim(),
    lr=1e-3,
    gamma=0.99
)

# 创建训练器
trainer = RLTrainer(agent, env)

# 开始训练
history = trainer.train(num_episodes=1000)

# 绘制训练曲线
trainer.plot_training_curves()
```

### 使用命令行

```bash
# 基础训练
python -m rl_template.main

# 使用不同算法
python -m rl_template.main --agent DoubleDQN --episodes 2000

# 使用Gym环境
python -m rl_template.main --env CartPole-v1 --agent DuelingDQN

# 创建配置文件
python -m rl_template.main --create-config

# 使用配置文件
python -m rl_template.main --config config.yaml
```

### 使用配置文件

创建 `config.yaml`:
```yaml
env_name: "CartPole"
agent_type: "DQN"
num_episodes: 2000
lr: 0.001
gamma: 0.99
epsilon: 1.0
epsilon_decay: 0.995
batch_size: 32
buffer_size: 50000
```

## 📖 详细用法

### 1. 环境

#### 内置CartPole环境
```python
from rl_template import CartPoleEnvironment

env = CartPoleEnvironment()
state = env.reset()
next_state, reward, done, info = env.step(action)
```

#### Gym环境包装器
```python
from rl_template import GymEnvironmentWrapper

env = GymEnvironmentWrapper("CartPole-v1")
```

#### 自定义环境
```python
from rl_template import Environment

class MyEnvironment(Environment):
    def reset(self):
        # 返回初始状态
        pass
    
    def step(self, action):
        # 返回 (next_state, reward, done, info)
        pass
    
    def get_state_dim(self):
        return 4
    
    def get_action_dim(self):
        return 2
```

### 2. 智能体

#### 标准DQN
```python
from rl_template import DQNAgent

agent = DQNAgent(
    state_dim=4,
    action_dim=2,
    lr=1e-3,
    gamma=0.99,
    epsilon=1.0,
    epsilon_decay=0.995,
    buffer_size=10000,
    batch_size=32
)
```

#### Double DQN
```python
from rl_template import DoubleDQNAgent

agent = DoubleDQNAgent(state_dim=4, action_dim=2)
```

#### 优先级经验回放DQN
```python
from rl_template import PrioritizedDQNAgent

agent = PrioritizedDQNAgent(
    state_dim=4, 
    action_dim=2,
    alpha=0.6,  # 优先级指数
    beta=0.4    # 重要性采样指数
)
```

### 3. 训练

#### 基础训练
```python
from rl_template import RLTrainer

trainer = RLTrainer(agent, env, save_dir="models")

history = trainer.train(
    num_episodes=1000,
    max_steps_per_episode=500,
    target_reward=195.0,  # 达到目标奖励后停止
    warmup_episodes=50,   # 预热回合数
    render=False,         # 是否渲染
    verbose=True          # 是否打印详细信息
)
```

#### 高级训练选项
```python
trainer = RLTrainer(
    agent=agent,
    env=env,
    save_dir="experiments/run1",
    log_interval=100,      # 日志间隔
    eval_interval=500,     # 评估间隔
    save_interval=1000,    # 保存间隔
    max_no_improvement=10  # 早停参数
)
```

### 4. 模型保存和加载

```python
# 保存模型
agent.save("model.pth")

# 加载模型
agent.load("model.pth")

# 训练器会自动保存最佳模型
trainer.train(num_episodes=1000)
# 最佳模型保存在 save_dir/best_model.pth
```

### 5. 结果分析

```python
# 绘制训练曲线
trainer.plot_training_curves("training_curves.png")

# 绘制评估曲线
trainer.plot_evaluation_curve("eval_curve.png")

# 生成训练报告
report = trainer.create_training_report("report.txt")
print(report)

# 加载训练历史
trainer.load_training_history("training_history.json")
```

## 🔧 配置参数

### 环境参数
- `env_name`: 环境名称 ("CartPole" 或 Gym环境名)

### 智能体参数
- `lr`: 学习率 (默认: 1e-3)
- `gamma`: 折扣因子 (默认: 0.99)
- `epsilon`: 初始探索率 (默认: 1.0)
- `epsilon_min`: 最小探索率 (默认: 0.01)
- `epsilon_decay`: 探索率衰减 (默认: 0.995)
- `buffer_size`: 经验回放缓冲区大小 (默认: 50000)
- `batch_size`: 训练批次大小 (默认: 32)
- `target_update_freq`: 目标网络更新频率 (默认: 100)

### 训练参数
- `num_episodes`: 训练回合数
- `max_steps_per_episode`: 每回合最大步数
- `target_reward`: 目标奖励
- `warmup_episodes`: 预热回合数

## 📊 输出文件

训练完成后，会在保存目录中生成以下文件:
- `best_model.pth`: 最佳性能模型
- `final_model.pth`: 最终模型
- `config.yaml`: 训练配置
- `training_history.json`: 训练历史数据
- `training_report.txt`: 训练报告
- `training_curves.png`: 训练曲线图
- `evaluation_curve.png`: 评估曲线图

## 🎯 示例结果

在CartPole环境上训练DQN智能体:
- 通常在500-1000回合内达到最优性能
- 目标奖励: 195 (连续100回合平均奖励)
- 训练时间: 几分钟 (CPU) 到几十秒 (GPU)

## 🔬 算法对比

| 算法 | 特点 | 适用场景 |
|------|------|----------|
| DQN | 基础算法 | 简单环境, 学习基础 |
| Double DQN | 减少过估计 | 需要稳定训练 |
| Dueling DQN | 分离价值函数 | 动作数量较多 |
| Prioritized DQN | 重要经验优先 | 复杂环境, 提高效率 |
| Noisy DQN | 参数噪声探索 | 需要更好探索策略 |

## 🛠 扩展开发

### 添加新的智能体算法
1. 继承 `DQNAgent` 类
2. 重写 `train()` 方法
3. 添加到 `main.py` 的算法选择中

### 添加新的网络架构
1. 继承 `nn.Module` 
2. 实现 `forward()` 方法
3. 在智能体中使用新网络

### 添加新的环境
1. 继承 `Environment` 类
2. 实现必要的抽象方法
3. 在 `main.py` 中添加环境创建逻辑

## 📋 依赖要求

- Python 3.7+
- PyTorch 1.9+
- NumPy 1.20+
- Matplotlib 3.3+
- PyYAML 5.4+

可选依赖:
- Gymnasium/Gym (OpenAI环境)
- TensorBoard (日志记录)
- Seaborn (更好的可视化)

## 🤝 贡献

欢迎提交问题和改进建议！

## 📄 许可证

MIT License

## 📞 联系

如有问题请提交 Issue 或联系开发者。