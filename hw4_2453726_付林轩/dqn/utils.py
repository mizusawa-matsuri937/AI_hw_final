from __future__ import annotations

import csv
import random
import shutil
from pathlib import Path
from typing import Iterable, Mapping

import numpy as np
import torch


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def ensure_dir(path: str | Path) -> Path:
    directory = Path(path)
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def save_training_csv(rows: Iterable[Mapping[str, float]], output_path: str | Path) -> None:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["episode", "reward", "epsilon", "loss"]
    with output_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def plot_rewards(rewards: list[float], output_path: str | Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    episodes = np.arange(1, len(rewards) + 1)
    if rewards:
        window = min(20, len(rewards))
        moving_average = np.convolve(rewards, np.ones(window) / window, mode="valid")
        ma_episodes = np.arange(window, len(rewards) + 1)
    else:
        moving_average = np.asarray([])
        ma_episodes = np.asarray([])

    plt.figure(figsize=(8, 5))
    plt.plot(episodes, rewards, label="Episode reward", alpha=0.75)
    if len(moving_average) > 0:
        plt.plot(ma_episodes, moving_average, label=f"{window}-episode moving average")
    plt.xlabel("Episode")
    plt.ylabel("Reward")
    plt.title("DQN Training Reward on CartPole-v1")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def copy_file(source: str | Path, destination: str | Path) -> None:
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination)
