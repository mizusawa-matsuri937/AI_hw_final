# 人工智能第 4 次项目作业：基于 DQN 的强化学习实验

## 基本信息

- 课程：人工智能
- 作业：第 4 次项目作业
- 主题：强化学习实验
- 姓名：付林轩
- 学号：2453726

## 项目简介

本项目实现了 Deep Q-Learning Network（DQN）算法，并在 Gymnasium 的 `CartPole-v1` 环境中训练智能体。项目包含训练脚本、评估脚本、DQN 核心模块、训练结果文件和后续制作 PPT 所需的素材文件。

本阶段只完成代码、README、依赖清单、训练结果和 PPT 素材，不包含 PPT 文件和讲述视频。

## DQN 算法简介

强化学习研究智能体如何通过与环境交互来学习策略。每一步交互中，智能体观察环境状态（state），选择动作（action），环境返回奖励（reward）和下一状态。训练目标是学习一个策略，使长期累计奖励尽可能高。

Q-learning 使用动作价值函数 Q(s, a) 估计在状态 s 执行动作 a 后能够获得的长期回报。传统 Q-learning 适合离散、小规模状态空间；DQN 使用神经网络近似 Q 函数，因此可以处理更复杂的状态表示。

本项目中的 DQN 包含以下关键机制：

- Q Network：根据当前状态输出每个动作的 Q 值。
- Target Q Network：用于计算 Bellman target，并定期与 Q Network 同步，提高训练稳定性。
- Replay Buffer：保存历史交互样本，训练时随机采样，减少连续样本相关性。
- epsilon-greedy：训练初期以较大概率随机探索，后期逐渐更多选择当前 Q 值最高的动作。
- Bellman target：使用 `reward + gamma * max Q(next_state, action)` 构造监督信号。
- TD loss / MSE loss：衡量当前 Q 值与 Bellman target 的差异，并通过梯度下降更新 Q Network。

## 文件结构

```text
hw4_2453726_付林轩/
├── README.md
├── requirements.txt
├── train.py
├── evaluate.py
├── dqn/
│   ├── __init__.py
│   ├── agent.py
│   ├── network.py
│   ├── replay_buffer.py
│   └── utils.py
├── results/
│   ├── training_rewards.csv
│   ├── reward_curve.png
│   └── model.pth
├── ppt_assets/
│   ├── reward_curve.png
│   ├── experiment_summary.md
│   └── ppt_outline_notes.md
└── tests/
    └── test_project_contract.py
```

## 环境依赖

建议使用 Python 3.10 或以上版本。主要依赖如下：

- PyTorch
- Gymnasium
- NumPy
- Matplotlib
- tqdm

当前机器如果 `python` 指向 Python 2.7，请不要直接使用 `python train.py`。建议明确使用 Python 3 或虚拟环境中的 Python。

## 安装方法

在项目父目录中创建虚拟环境：

```powershell
C:\Users\flx20\miniconda3\python.exe -m venv D:\AI_hw4\.venv
```

安装依赖：

```powershell
D:\AI_hw4\.venv\Scripts\python.exe -m pip install -r D:\AI_hw4\hw4_2453726_付林轩\requirements.txt
```

进入项目目录：

```powershell
cd D:\AI_hw4\hw4_2453726_付林轩
```

## 训练方法

使用默认参数训练：

```powershell
D:\AI_hw4\.venv\Scripts\python.exe train.py
```

指定训练轮数：

```powershell
D:\AI_hw4\.venv\Scripts\python.exe train.py --episodes 300
```

指定更多超参数：

```powershell
D:\AI_hw4\.venv\Scripts\python.exe train.py --episodes 300 --lr 0.001 --gamma 0.99 --batch_size 64
```

支持的主要参数包括：

- `--env`
- `--episodes`
- `--lr`
- `--gamma`
- `--batch_size`
- `--buffer_size`
- `--epsilon_start`
- `--epsilon_end`
- `--epsilon_decay`
- `--target_update`
- `--seed`
- `--save_dir`

## 测试方法

训练后运行评估脚本：

```powershell
D:\AI_hw4\.venv\Scripts\python.exe evaluate.py --model results/model.pth
```

指定测试轮数：

```powershell
D:\AI_hw4\.venv\Scripts\python.exe evaluate.py --model results/model.pth --episodes 10
```

脚本会输出每轮奖励和平均奖励。如果模型文件不存在，程序会给出清楚提示。

## 结果文件说明

- `results/model.pth`：训练完成后保存的 DQN 模型参数和环境信息。
- `results/training_rewards.csv`：每一轮 episode 的奖励、epsilon 和平均 loss 日志。
- `results/reward_curve.png`：训练奖励曲线图。
- `ppt_assets/reward_curve.png`：复制给后续 PPT 使用的奖励曲线图。
- `ppt_assets/experiment_summary.md`：实验环境、算法、超参数和结果分析摘要。
- `ppt_assets/ppt_outline_notes.md`：第二阶段制作 PPT 时可使用的页码和内容提纲。

## 实验现象简要分析

在 CartPole-v1 环境中，奖励曲线一般会随着训练逐渐上升。训练初期，epsilon 较大，智能体会频繁进行随机探索，因此奖励波动较明显。随着经验回放池积累更多样本、epsilon 逐渐下降，智能体会更多选择当前 Q Network 估计更优的动作，策略逐步稳定。

Target Network 和 Replay Buffer 是 DQN 提升稳定性的关键。Target Network 减少了训练目标快速变化的问题，Replay Buffer 通过随机采样降低了连续样本之间的相关性。

## 常见问题

### Gymnasium 安装失败怎么办？

请先升级 pip：

```powershell
D:\AI_hw4\.venv\Scripts\python.exe -m pip install --upgrade pip
```

然后重新安装依赖：

```powershell
D:\AI_hw4\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### 训练时间太长怎么办？

可以减少训练轮数，例如：

```powershell
D:\AI_hw4\.venv\Scripts\python.exe train.py --episodes 50
```

也可以减小网络规模：

```powershell
D:\AI_hw4\.venv\Scripts\python.exe train.py --hidden_dim 64
```

### 模型文件不存在怎么办？

请先运行训练脚本生成模型：

```powershell
D:\AI_hw4\.venv\Scripts\python.exe train.py
```

训练完成后再运行：

```powershell
D:\AI_hw4\.venv\Scripts\python.exe evaluate.py --model results/model.pth
```

### 中文路径可能导致什么问题？

本项目文件夹包含中文姓名。正常情况下 Python 3 可以处理 UTF-8 路径；如果某些第三方工具在中文路径下报错，可以将项目复制到纯英文路径下运行，例如 `D:\AI_hw4\hw4_dqn`，但提交时仍按 `hw4_2453726_付林轩` 命名。

## 参考文献

1. Mnih, V. et al. Playing Atari with Deep Reinforcement Learning. https://arxiv.org/abs/1312.5602
2. GitHub 参考项目：github.com/floringogianu/atari-agents
