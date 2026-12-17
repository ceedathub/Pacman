import math
import random
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from drl.environment import PacmanEnv
from drl.agent import DQNAgent
from drl import config
from drl.train import save_checkpoint, load_checkpoint


class DQNAgentTests(unittest.TestCase):

    def test_agent_update(self):
        random.seed(42)
        torch.manual_seed(42)
        env = PacmanEnv("testClassic", encoder_version=2)
        try:
            state, info = env.reset(seed=42)
            agent = DQNAgent(
                state.shape,
                num_actions=env.action_space.n,
                batch_size=8,
                double_dqn=True,
                reward_scale=0.01,
                device="cpu"
            )
            before = [p.detach().clone() for p in agent.policy_net.parameters()]

            for _ in range(32):
                action = agent.select_action(
                    state, info["action_mask"], epsilon=1.0
                )
                next_state, reward, terminated, truncated, next_info = env.step(action)
                agent.remember(
                    state, action, reward, next_state, terminated,
                    next_info["action_mask"]
                )
                state, info = next_state, next_info
                if terminated or truncated:
                    state, info = env.reset()

            loss = agent.update()
            self.assertIsNotNone(loss)
            self.assertTrue(math.isfinite(loss))
            self.assertTrue(any(
                not torch.equal(old, new)
                for old, new in zip(before, agent.policy_net.parameters())
            ))
            self.assertIsNotNone(agent.last_q_stats)
            self.assertTrue(all(math.isfinite(x) for x in agent.last_q_stats))
        finally:
            env.close()

    def test_bellman_targets(self):
        # Action 2 has the largest Q-value but is illegal.
        # Online prefers action 1; target prefers action 0.
        # Terminal transition has no legal action and no bootstrap.
        agent = DQNAgent((11, 10, 5), gamma=0.9, device="cpu")
        states = torch.zeros((2, 11, 10, 5))
        rewards = torch.tensor([10.0, -500.0])
        terminated = torch.tensor([False, True])
        masks = torch.tensor([
            [True, True, False, False, False],
            [False, False, False, False, False]
        ])
        online = torch.tensor([[2., 8., 100., 0., 0.]], requires_grad=True)
        target = torch.tensor([[10., 4., 200., 0., 0.]])

        with patch.object(agent.policy_net, "forward", return_value=online), \
             patch.object(agent.target_net, "forward", return_value=target):
            agent.double_dqn = False
            dqn = agent.compute_targets(rewards, states, terminated, masks)
            torch.testing.assert_close(dqn, torch.tensor([19., -500.]))

            agent.double_dqn = True
            ddqn = agent.compute_targets(rewards, states, terminated, masks)
            torch.testing.assert_close(ddqn, torch.tensor([13.6, -500.]))
            self.assertFalse(ddqn.requires_grad)

            agent.reward_scale = 0.01
            scaled = agent.compute_targets(rewards, states, terminated, masks)
            torch.testing.assert_close(scaled, torch.tensor([3.7, -5.]))
            self.assertTrue(torch.isfinite(scaled).all().item())

    def test_checkpoint_roundtrip_and_config_guard(self):
        shape = (11, 10, 5)

        def make_agent():
            return DQNAgent(
                shape, lr=config.LEARNING_RATE, gamma=config.GAMMA,
                batch_size=config.BATCH_SIZE, buffer_capacity=config.BUFFER_SIZE,
                target_update=config.TARGET_UPDATE_INTERVAL,
                double_dqn=config.DOUBLE_DQN, reward_scale=config.REWARD_SCALE,
                device="cpu"
            )

        agent = make_agent()
        state = np.zeros(shape, dtype=np.float32)
        mask = np.ones(5, dtype=np.int8)
        agent.remember(state, 0, 10.0, state, False, mask)
        agent.train_steps = 17
        args = SimpleNamespace(episodes=3, warmup_steps=config.WARMUP_STEPS)

        with TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "latest.pt"
            save_checkpoint(agent, checkpoint, 2, 90, shape, args, full=True)

            restored = make_agent()
            start_episode, step = load_checkpoint(restored, checkpoint, shape, args)
            self.assertEqual((start_episode, step), (3, 90))
            self.assertEqual(restored.train_steps, 17)
            self.assertEqual(len(restored.memory), 1)
            self.assertEqual(restored.memory.sample(1)[0][2], 10.0)
            for before, after in zip(
                agent.policy_net.parameters(), restored.policy_net.parameters()
            ):
                torch.testing.assert_close(before, after)

            with patch.object(config, "DOUBLE_DQN", not config.DOUBLE_DQN):
                with self.assertRaisesRegex(ValueError, "DOUBLE_DQN"):
                    load_checkpoint(restored, checkpoint, shape, args)

    def test_invalid_reward_scale(self):
        for invalid in (0.0, -1.0, float("nan"), float("inf")):
            with self.subTest(scale=invalid), self.assertRaises(ValueError):
                DQNAgent((11, 10, 5), reward_scale=invalid, device="cpu")


if __name__ == "__main__":
    unittest.main()
