# 实验结果摘要

## 实验环境

- 课程：人工智能
- 作业：第 4 次项目作业
- 姓名：付林轩
- 学号：2453726
- Python：建议 3.10 或以上
- 深度学习框架：PyTorch
- 强化学习环境：Gymnasium `CartPole-v1`
- 运行设备：CPU 即可运行

## 算法名称

Deep Q-Learning Network（DQN）

## 主要超参数

- 环境：`CartPole-v1`
- 默认训练轮数：50 episodes
- 学习率：0.001
- 折扣因子 gamma：0.99
- batch size：64
- replay buffer size：10000
- epsilon：从 1.0 衰减到 0.05
- target network 更新间隔：10 episodes

## 训练结果概述

训练完成后，程序会在 `results/` 中保存模型、训练奖励日志和奖励曲线图，并将奖励曲线复制到 `ppt_assets/reward_curve.png`，便于后续制作实验报告 PPT。

## 奖励曲线说明

奖励曲线的横轴是训练轮数，纵轴是每一轮 episode 的总奖励。DQN 初期因为 epsilon 较高，会进行较多随机探索，因此奖励波动通常较大；随着经验回放池积累样本、epsilon 逐渐降低，智能体会更多选择当前 Q 网络认为更优的动作，奖励整体趋势通常会上升。

## 可写入 PPT 的结果分析段落

本实验使用 DQN 在 CartPole-v1 环境中训练智能体。DQN 使用神经网络近似动作价值函数，并通过 Replay Buffer 打破连续样本之间的相关性，通过 Target Network 缓解目标值快速变化带来的不稳定。训练初期智能体以探索为主，奖励波动较明显；训练后期随着经验积累和 epsilon 衰减，策略逐渐稳定，奖励曲线整体呈上升趋势，说明 DQN 能够学习到维持杆子平衡的有效动作策略。
