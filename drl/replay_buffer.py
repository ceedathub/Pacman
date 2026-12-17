
# drl/replay_buffer.py

from collections import deque
import random
import numpy as np
import torch


class ReplayBuffer:

    def __init__(self, capacity=50000):
        self.buffer = deque(maxlen=capacity)

    def push(self, transition):
        self.buffer.append(transition)

    def sample(self, batch_size):
        return random.sample(
            self.buffer, batch_size
        )

    def __len__(self):
        return len(self.buffer)

    def state_dict(self):

        if not self.buffer:
            return {"transitions": None}

        states, actions, rewards, next_states, \
            terminated, next_masks = zip(*self.buffer)

        return {
            "transitions": (
                torch.from_numpy(np.stack(states)),
                torch.tensor(actions, dtype=torch.long),
                torch.tensor(rewards, dtype=torch.float32),
                torch.from_numpy(np.stack(next_states)),
                torch.tensor(terminated, dtype=torch.bool),
                torch.from_numpy(np.stack(next_masks))
            )
        }

    def load_state_dict(self, state_dict):

        self.buffer.clear()

        transitions = state_dict["transitions"]

        if transitions is None:
            return

        for s, a, r, ns, done, mask in zip(*transitions):

            self.push((
                s.cpu().numpy().copy(),
                int(a.item()),
                float(r.item()),
                ns.cpu().numpy().copy(),
                bool(done.item()),
                mask.cpu().numpy().copy()
            ))
