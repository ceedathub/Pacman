# drl/model.py

import torch
import torch.nn as nn


class DQN(nn.Module):

    def __init__(self, channels, height, width,
                 num_actions=5):

        super().__init__()

        self.network = nn.Sequential(

            nn.Conv2d(channels, 32, 3, padding=1),
            nn.ReLU(),

            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(),

            nn.Flatten(),

            nn.Linear(64 * height * width, 128),
            nn.ReLU(),

            nn.Linear(128, num_actions)
        )

    def forward(self, x):
        return self.network(x)