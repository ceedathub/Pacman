
# drl/agent.py

import math
import random
import numpy as np
import torch
import torch.nn as nn

from drl.model import DQN
from drl.replay_buffer import ReplayBuffer


class DQNAgent:

    def __init__(
        self,
        input_shape,
        num_actions=5,
        lr=1e-4,
        gamma=0.99,
        batch_size=64,
        buffer_capacity=50000,
        target_update=1000,
        device=None,
        double_dqn=False,
        reward_scale=1.0
    ):
        self.device = torch.device(
            device or (
                "cuda" if torch.cuda.is_available()
                else "cpu"
            )
        )

        self.gamma = gamma
        self.batch_size = batch_size
        self.target_update = target_update
        self.train_steps = 0
        self.double_dqn = bool(double_dqn)
        self.reward_scale = float(reward_scale)
        if not math.isfinite(self.reward_scale) or self.reward_scale <= 0:
            raise ValueError("reward_scale must be finite and positive")
        self.last_q_stats = None

        # Policy Network
        self.policy_net = DQN(
            *input_shape,
            num_actions=num_actions
        ).to(self.device)

        # Target Network
        self.target_net = DQN(
            *input_shape,
            num_actions=num_actions
        ).to(self.device)

        self.target_net.load_state_dict(
            self.policy_net.state_dict()
        )

        self.target_net.eval()
        self.target_net.requires_grad_(False)

        # Training components
        self.optimizer = torch.optim.Adam(
            self.policy_net.parameters(),
            lr=lr
        )

        self.loss_fn = nn.SmoothL1Loss()
        self.memory = ReplayBuffer(buffer_capacity)

    def select_action(self, state, action_mask, epsilon):

        legal_actions = np.flatnonzero(action_mask)

        if len(legal_actions) == 0:
            raise ValueError("No legal actions available")

        # Exploration
        if random.random() < epsilon:
            return int(random.choice(legal_actions))

        # Exploitation
        with torch.no_grad():

            state_tensor = torch.as_tensor(
                state,
                dtype=torch.float32,
                device=self.device
            ).unsqueeze(0)

            q_values = self.policy_net(
                state_tensor
            ).squeeze(0)

            mask = torch.as_tensor(
                action_mask,
                dtype=torch.bool,
                device=self.device
            )

            q_values = q_values.masked_fill(
                ~mask, -torch.inf
            )

            return int(q_values.argmax().item())

    def remember(
        self,
        state,
        action,
        reward,
        next_state,
        terminated,
        next_action_mask
    ):
        transition = (
            state.copy(),
            int(action),
            float(reward),
            next_state.copy(),
            bool(terminated),
            next_action_mask.copy()
        )

        self.memory.push(transition)

    @torch.no_grad()
    def compute_targets(self, rewards, next_states, terminated, next_masks):
        # Terminal transitions have no future Q-value.
        next_q = torch.zeros_like(rewards)
        active = ~terminated

        if active.any():
            masks = next_masks[active]
            if not masks.any(dim=1).all():
                raise ValueError("Non-terminal state has no legal action")

            active_states = next_states[active]
            target_values = self.target_net(active_states)

            if self.double_dqn:
                # Online network selects the best legal action.
                policy_values = self.policy_net(active_states)
                policy_values = policy_values.masked_fill(~masks, -torch.inf)
                next_actions = policy_values.argmax(dim=1, keepdim=True)

                # Target network evaluates that action.
                next_q[active] = target_values.gather(
                    1, next_actions
                ).squeeze(1)
            else:
                # Original DQN for controlled comparisons.
                target_values = target_values.masked_fill(~masks, -torch.inf)
                next_q[active] = target_values.max(dim=1).values

        # Keep raw rewards in replay and logs; scale only the training target.
        return rewards * self.reward_scale + self.gamma * next_q

    def update(self):

        if len(self.memory) < self.batch_size:
            return None

        batch = self.memory.sample(self.batch_size)

        (
            states,
            actions,
            rewards,
            next_states,
            terminated,
            next_masks
        ) = zip(*batch)

        # Convert batch to tensors
        states = torch.as_tensor(
            np.stack(states),
            dtype=torch.float32,
            device=self.device
        )

        next_states = torch.as_tensor(
            np.stack(next_states),
            dtype=torch.float32,
            device=self.device
        )

        actions = torch.tensor(
            actions,
            dtype=torch.long,
            device=self.device
        ).unsqueeze(1)

        rewards = torch.tensor(
            rewards,
            dtype=torch.float32,
            device=self.device
        )

        terminated = torch.tensor(
            terminated,
            dtype=torch.bool,
            device=self.device
        )

        next_masks = torch.as_tensor(
            np.stack(next_masks),
            dtype=torch.bool,
            device=self.device
        )

        # Predicted Q(s, a)
        current_q = self.policy_net(states).gather(
            1, actions
        ).squeeze(1)

        # Bellman target
        target_q = self.compute_targets(
            rewards, next_states, terminated, next_masks
        )

        # Loss and backpropagation
        loss = self.loss_fn(current_q, target_q)
        if not torch.isfinite(loss).item():
            raise RuntimeError("Non-finite loss detected before optimizer step")

        # Diagnostics in the network's reward units.
        with torch.no_grad():
            self.last_q_stats = tuple(torch.stack((
                current_q.abs().mean(),
                (target_q - current_q).abs().mean()
            )).cpu().tolist())

        self.optimizer.zero_grad()
        loss.backward()

        nn.utils.clip_grad_norm_(
            self.policy_net.parameters(),
            max_norm=10.0,
            error_if_nonfinite=True
        )

        self.optimizer.step()

        self.train_steps += 1

        # Periodic Target Network update
        if self.train_steps % self.target_update == 0:
            self.sync_target()

        return loss.item()

    def sync_target(self):
        self.target_net.load_state_dict(
            self.policy_net.state_dict()
        )
