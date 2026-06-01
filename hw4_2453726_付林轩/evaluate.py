from __future__ import annotations

import argparse
import sys
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a trained DQN model.")
    parser.add_argument("--model", default="results/model.pth", help="Path to saved model file.")
    parser.add_argument("--episodes", type=int, default=10, help="Number of evaluation episodes.")
    parser.add_argument("--env", default=None, help="Override environment name from checkpoint.")
    parser.add_argument("--seed", type=int, default=123, help="Random seed for evaluation.")
    return parser.parse_args()


def import_dependencies():
    try:
        import gymnasium as gym

        from dqn.agent import DQNAgent
        from dqn.utils import set_seed
    except ImportError as exc:
        print(
            "依赖导入失败。请先运行：python -m pip install -r requirements.txt\n"
            f"原始错误：{exc}",
            file=sys.stderr,
        )
        raise SystemExit(1) from exc
    return gym, DQNAgent, set_seed


def main() -> int:
    args = parse_args()
    model_path = Path(args.model)
    if not model_path.exists():
        print(f"模型文件不存在：{model_path}。请先运行 train.py 生成 results/model.pth。", file=sys.stderr)
        return 1
    if args.episodes <= 0:
        print("--episodes 必须大于 0。", file=sys.stderr)
        return 1

    gym, DQNAgent, set_seed = import_dependencies()
    set_seed(args.seed)

    try:
        agent, checkpoint = DQNAgent.load(model_path)
    except Exception as exc:
        print(f"模型加载失败：{exc}", file=sys.stderr)
        return 1

    env_name = args.env or checkpoint.get("env_name", "CartPole-v1")
    try:
        env = gym.make(env_name)
    except Exception as exc:
        print(f"无法创建环境 {env_name}。原始错误：{exc}", file=sys.stderr)
        return 1

    rewards = []
    try:
        for episode in range(1, args.episodes + 1):
            state, _ = env.reset(seed=args.seed + episode)
            total_reward = 0.0
            done = False
            while not done:
                action = agent.select_action(state, evaluate=True)
                state, reward, terminated, truncated, _ = env.step(action)
                done = terminated or truncated
                total_reward += float(reward)
            rewards.append(total_reward)
            print(f"Episode {episode}: reward = {total_reward:.2f}")
    finally:
        env.close()

    average_reward = sum(rewards) / len(rewards)
    print(f"Average reward: {average_reward:.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
