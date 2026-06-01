# PPT 制作提纲建议

建议正文控制在 8 页左右，满足作业中“除封面、目录、结尾页，正文内容不超过 10 页”的要求。

1. 封面
   - 标题：人工智能第 4 次项目作业：基于 DQN 的强化学习实验
   - 姓名：付林轩
   - 学号：2453726

2. 目录
   - 实验背景
   - DQN 算法流程
   - 代码结构
   - 实验设置
   - 实验结果分析
   - 总结

3. 强化学习问题介绍
   - 状态、动作、奖励的定义
   - CartPole-v1 环境目标

4. DQN 算法核心思想
   - Q-learning 与动作价值函数
   - 用神经网络近似 Q 函数
   - epsilon-greedy 探索策略

5. DQN 训练流程
   - 环境交互
   - Replay Buffer
   - Bellman target
   - TD loss / MSE loss
   - Target Network 同步

6. 代码结构介绍
   - 插入项目文件结构
   - 重点介绍 `train.py`、`evaluate.py`、`dqn/agent.py`

7. 实验设置
   - 环境：CartPole-v1
   - 训练轮数、学习率、gamma、batch size、epsilon 设置

8. 实验结果
   - 插入 `ppt_assets/reward_curve.png`
   - 说明奖励随训练逐渐提升的趋势

9. 结果分析
   - 初期波动原因：探索较多
   - 稳定性来源：经验回放和目标网络
   - 训练效果与局限

10. 总结
    - DQN 实现了从交互数据中学习策略
    - CartPole 实验验证了算法基本有效
    - 后续可尝试更复杂环境或调参
