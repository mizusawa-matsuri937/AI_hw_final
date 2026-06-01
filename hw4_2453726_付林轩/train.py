from __future__ import annotations

import argparse
import statistics
import sys
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a DQN agent on Gymnasium environments.")
    parser.add_argument("--env", default="CartPole-v1", help="Gymnasium environment name.")
    parser.add_argument("--episodes", type=int, default=50, help="Number of training episodes.")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate for Adam optimizer.")
    parser.add_argument("--gamma", type=float, default=0.99, help="Discount factor.")
    parser.add_argument("--batch_size", type=int, default=64, help="Mini-batch size.")
    parser.add_argument("--buffer_size", type=int, default=10_000, help="Replay buffer capacity.")
    parser.add_argument("--epsilon_start", type=float, default=1.0, help="Initial epsilon.")
    parser.add_argument("--epsilon_end", type=float, default=0.05, help="Minimum epsilon.")
    parser.add_argument("--epsilon_decay", type=float, default=300.0, help="Epsilon decay speed.")
    parser.add_argument("--target_update", type=int, default=10, help="Target network sync interval.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--save_dir", default="results", help="Directory for model and training logs.")
    parser.add_argument("--ppt_dir", default="ppt_assets", help="Directory for PPT-ready assets.")
    parser.add_argument("--hidden_dim", type=int, default=128, help="Hidden layer width.")
    parser.add_argument("--max_steps", type=int, default=500, help="Optional per-episode step cap.")
    return parser.parse_args()


def import_dependencies():
    try:
        import gymnasium as gym
        from tqdm import trange

        from dqn.agent import DQNAgent
        from dqn.utils import copy_file, ensure_dir, plot_rewards, save_training_csv, set_seed
    except ImportError as exc:
        print(
            "依赖导入失败。请先运行：python -m pip install -r requirements.txt\n"
            f"原始错误：{exc}",
            file=sys.stderr,
        )
        raise SystemExit(1) from exc
    return gym, trange, DQNAgent, copy_file, ensure_dir, plot_rewards, save_training_csv, set_seed


def main() -> int:
    args = parse_args()
    if args.episodes <= 0:
        print("--episodes 必须大于 0。", file=sys.stderr)
        return 1
    if args.target_update <= 0:
        print("--target_update 必须大于 0。", file=sys.stderr)
        return 1

    gym, trange, DQNAgent, copy_file, ensure_dir, plot_rewards, save_training_csv, set_seed = import_dependencies()
    set_seed(args.seed)
    save_dir = ensure_dir(args.save_dir)
    ppt_dir = ensure_dir(args.ppt_dir)

    try:
        env = gym.make(args.env)
    except Exception as exc:
        print(f"无法创建环境 {args.env}。请确认 Gymnasium 已安装且环境名称正确。原始错误：{exc}", file=sys.stderr)
        return 1

    try:
        state_dim = env.observation_space.shape[0]
        action_dim = env.action_space.n
        agent = DQNAgent(
            state_dim=state_dim,
            action_dim=action_dim,
            lr=args.lr,
            gamma=args.gamma,
            batch_size=args.batch_size,
            buffer_size=args.buffer_size,
            epsilon_start=args.epsilon_start,
            epsilon_end=args.epsilon_end,
            epsilon_decay=args.epsilon_decay,
            hidden_dim=args.hidden_dim,
        )

        logs = []
        rewards = []
        progress = trange(1, args.episodes + 1, desc="Training", unit="episode")
        for episode in progress:
            state, _ = env.reset(seed=args.seed + episode)
            total_reward = 0.0
            losses = []

            for _ in range(args.max_steps):
                action = agent.select_action(state)
                next_state, reward, terminated, truncated, _ = env.step(action)
                done = terminated or truncated
                agent.replay_buffer.push(state, action, reward, next_state, done)
                loss = agent.update()
                if loss is not None:
                    losses.append(loss)
                state = next_state
                total_reward += float(reward)
                if done:
                    break

            if episode % args.target_update == 0:
                agent.sync_target_network()

            mean_loss = statistics.fmean(losses) if losses else 0.0
            rewards.append(total_reward)
            logs.append(
                {
                    "episode": episode,
                    "reward": round(total_reward, 4),
                    "epsilon": round(agent.epsilon(), 6),
                    "loss": round(mean_loss, 6),
                }
            )
            recent_rewards = rewards[-10:]
            progress.set_postfix(
                reward=f"{total_reward:.1f}",
                avg10=f"{statistics.fmean(recent_rewards):.1f}",
                eps=f"{agent.epsilon():.3f}",
            )

        model_path = save_dir / "model.pth"
        csv_path = save_dir / "training_rewards.csv"
        curve_path = save_dir / "reward_curve.png"
        ppt_curve_path = ppt_dir / "reward_curve.png"

        agent.save(model_path, env_name=args.env)
        save_training_csv(logs, csv_path)
        plot_rewards(rewards, curve_path)
        copy_file(curve_path, ppt_curve_path)
    finally:
        env.close()

    print("训练完成")
    print(f"模型文件：{model_path}")
    print(f"训练日志：{csv_path}")
    print(f"奖励曲线：{curve_path}")
    print(f"PPT 曲线素材：{ppt_curve_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
