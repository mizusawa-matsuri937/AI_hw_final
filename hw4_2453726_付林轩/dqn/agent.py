from __future__ import annotations

import math
import pickle
import random
from pathlib import Path
from typing import Dict

import numpy as np
import torch
from torch import nn, optim

from .network import QNetwork
from .replay_buffer import ReplayBuffer


class DQNAgent:
    """DQN agent with online network, target network and epsilon-greedy policy."""

    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        lr: float = 1e-3,
        gamma: float = 0.99,
        batch_size: int = 64,
        buffer_size: int = 10_000,
        epsilon_start: float = 1.0,
        epsilon_end: float = 0.05,
        epsilon_decay: float = 300.0,
        hidden_dim: int = 128,
        device: str | None = None,
    ) -> None:
        self.state_dim = int(state_dim)
        self.action_dim = int(action_dim)
        self.gamma = float(gamma)
        self.batch_size = int(batch_size)
        self.epsilon_start = float(epsilon_start)
        self.epsilon_end = float(epsilon_end)
        self.epsilon_decay = float(epsilon_decay)
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))

        self.q_network = QNetwork(self.state_dim, self.action_dim, hidden_dim).to(self.device)
        self.target_network = QNetwork(self.state_dim, self.action_dim, hidden_dim).to(self.device)
        self.sync_target_network()
        self.target_network.eval()

        self.replay_buffer = ReplayBuffer(buffer_size)
        self.optimizer = optim.Adam(self.q_network.parameters(), lr=lr)
        self.loss_fn = nn.MSELoss()
        self.steps_done = 0

    def epsilon(self) -> float:
        decay = math.exp(-self.steps_done / self.epsilon_decay)
        return self.epsilon_end + (self.epsilon_start - self.epsilon_end) * decay

    def select_action(self, state: np.ndarray, evaluate: bool = False) -> int:
        if not evaluate and random.random() < self.epsilon():
            self.steps_done += 1
            return random.randrange(self.action_dim)

        state_tensor = torch.as_tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
        with torch.no_grad():
            action = int(self.q_network(state_tensor).argmax(dim=1).item())
        if not evaluate:
            self.steps_done += 1
        return action

    def update(self) -> float | None:
        if len(self.replay_buffer) < self.batch_size:
            return None

        states, actions, rewards, next_states, dones = self.replay_buffer.sample(self.batch_size)
        states_tensor = torch.as_tensor(states, dtype=torch.float32, device=self.device)
        actions_tensor = torch.as_tensor(actions, dtype=torch.int64, device=self.device).unsqueeze(1)
        rewards_tensor = torch.as_tensor(rewards, dtype=torch.float32, device=self.device).unsqueeze(1)
        next_states_tensor = torch.as_tensor(next_states, dtype=torch.float32, device=self.device)
        dones_tensor = torch.as_tensor(dones, dtype=torch.float32, device=self.device).unsqueeze(1)

        # Q(s, a) comes from the online network for the action actually taken.
        current_q = self.q_network(states_tensor).gather(1, actions_tensor)

        # Bellman target uses the target network to stabilize bootstrapping.
        with torch.no_grad():
            max_next_q = self.target_network(next_states_tensor).max(dim=1, keepdim=True).values
            target_q = rewards_tensor + self.gamma * (1.0 - dones_tensor) * max_next_q

        loss = self.loss_fn(current_q, target_q)
        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.q_network.parameters(), max_norm=10.0)
        self.optimizer.step()
        return float(loss.item())

    def sync_target_network(self) -> None:
        self.target_network.load_state_dict(self.q_network.state_dict())

    def save(self, path: str | Path, env_name: str) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "model_state_dict": self.q_network.state_dict(),
                "state_dim": int(self.state_dim),
                "action_dim": int(self.action_dim),
                "env_name": str(env_name),
            },
            path,
        )

    @staticmethod
    def load(path: str | Path, device: str | None = None) -> tuple["DQNAgent", Dict]:
        try:
            checkpoint = torch.load(path, map_location=device or "cpu")
        except pickle.UnpicklingError:
            # Compatibility for older checkpoints containing NumPy scalar metadata.
            checkpoint = torch.load(path, map_location=device or "cpu", weights_only=False)
        agent = DQNAgent(
            state_dim=int(checkpoint["state_dim"]),
            action_dim=int(checkpoint["action_dim"]),
            device=device or "cpu",
        )
        agent.q_network.load_state_dict(checkpoint["model_state_dict"])
        agent.sync_target_network()
        return agent, checkpoint
