import csv
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))


class ProjectContractTest(unittest.TestCase):
    def test_replay_buffer_capacity_and_sample_shape(self):
        from dqn.replay_buffer import ReplayBuffer

        buffer = ReplayBuffer(capacity=3)
        for index in range(5):
            state = [float(index), 0.0, 0.0, 0.0]
            next_state = [float(index + 1), 0.0, 0.0, 0.0]
            buffer.push(state, index % 2, float(index), next_state, False)

        self.assertEqual(len(buffer), 3)
        states, actions, rewards, next_states, dones = buffer.sample(2)
        self.assertEqual(states.shape, (2, 4))
        self.assertEqual(actions.shape, (2,))
        self.assertEqual(rewards.shape, (2,))
        self.assertEqual(next_states.shape, (2, 4))
        self.assertEqual(dones.shape, (2,))

    def test_train_help_exposes_required_arguments(self):
        result = subprocess.run(
            [sys.executable, str(PROJECT_ROOT / "train.py"), "--help"],
            cwd=PROJECT_ROOT,
            text=True,
            capture_output=True,
            check=True,
        )

        for option in [
            "--env",
            "--episodes",
            "--lr",
            "--gamma",
            "--batch_size",
            "--buffer_size",
            "--epsilon_start",
            "--epsilon_end",
            "--epsilon_decay",
            "--target_update",
            "--seed",
            "--save_dir",
        ]:
            self.assertIn(option, result.stdout)

    def test_evaluate_reports_missing_model_cleanly(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            missing_model = Path(temp_dir) / "missing_model.pth"
            result = subprocess.run(
                [
                    sys.executable,
                    str(PROJECT_ROOT / "evaluate.py"),
                    "--model",
                    str(missing_model),
                ],
                cwd=PROJECT_ROOT,
                text=True,
                capture_output=True,
            )

        self.assertNotEqual(result.returncode, 0)
        self.assertIn("模型文件不存在", result.stderr)

    def test_evaluate_prints_average_reward_label(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            model_path = temp_path / "results" / "model.pth"
            subprocess.run(
                [
                    sys.executable,
                    str(PROJECT_ROOT / "train.py"),
                    "--episodes",
                    "2",
                    "--batch_size",
                    "4",
                    "--save_dir",
                    str(temp_path / "results"),
                    "--ppt_dir",
                    str(temp_path / "ppt_assets"),
                ],
                cwd=PROJECT_ROOT,
                text=True,
                capture_output=True,
                check=True,
            )
            result = subprocess.run(
                [
                    sys.executable,
                    str(PROJECT_ROOT / "evaluate.py"),
                    "--model",
                    str(model_path),
                    "--episodes",
                    "1",
                ],
                cwd=PROJECT_ROOT,
                text=True,
                capture_output=True,
                check=True,
            )

        self.assertIn("Average reward:", result.stdout)

    def test_agent_checkpoint_loads_with_numpy_scalar_dimensions(self):
        import numpy as np

        from dqn.agent import DQNAgent

        with tempfile.TemporaryDirectory() as temp_dir:
            model_path = Path(temp_dir) / "model.pth"
            agent = DQNAgent(state_dim=np.int64(4), action_dim=np.int64(2), batch_size=2)
            agent.save(model_path, env_name="CartPole-v1")
            loaded_agent, checkpoint = DQNAgent.load(model_path)

        self.assertEqual(loaded_agent.state_dim, 4)
        self.assertEqual(loaded_agent.action_dim, 2)
        self.assertEqual(checkpoint["env_name"], "CartPole-v1")

    def test_short_training_generates_required_outputs(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            save_dir = temp_path / "results"
            ppt_dir = temp_path / "ppt_assets"
            result = subprocess.run(
                [
                    sys.executable,
                    str(PROJECT_ROOT / "train.py"),
                    "--episodes",
                    "2",
                    "--batch_size",
                    "4",
                    "--target_update",
                    "1",
                    "--save_dir",
                    str(save_dir),
                    "--ppt_dir",
                    str(ppt_dir),
                ],
                cwd=PROJECT_ROOT,
                text=True,
                capture_output=True,
                check=True,
            )

            self.assertIn("训练完成", result.stdout)
            self.assertTrue((save_dir / "model.pth").exists())
            self.assertTrue((save_dir / "training_rewards.csv").exists())
            self.assertTrue((save_dir / "reward_curve.png").exists())
            self.assertTrue((ppt_dir / "reward_curve.png").exists())

            with (save_dir / "training_rewards.csv").open(newline="", encoding="utf-8") as file:
                rows = list(csv.DictReader(file))
            self.assertEqual(len(rows), 2)
            self.assertLessEqual({"episode", "reward", "epsilon", "loss"}, set(rows[0]))


if __name__ == "__main__":
    unittest.main()
