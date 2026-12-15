
# drl/agent.py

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
        device=None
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
        with torch.no_grad():

            next_q = torch.zeros_like(rewards)
            active = ~terminated

            if active.any():

                masks = next_masks[active]

                if not masks.any(dim=1).all():
                    raise ValueError(
                        "Non-terminal state has no legal action"
                    )

                values = self.target_net(
                    next_states[active]
                )

                values = values.masked_fill(
                    ~masks, -torch.inf
                )

                next_q[active] = values.max(dim=1).values

            target_q = rewards + self.gamma * next_q

        # Loss and backpropagation
        loss = self.loss_fn(current_q, target_q)

        self.optimizer.zero_grad()
        loss.backward()

        nn.utils.clip_grad_norm_(
            self.policy_net.parameters(),
            max_norm=10.0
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
