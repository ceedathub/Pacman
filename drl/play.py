
# drl/play.py

import argparse
import random
import torch

from drl.framework import load_layout, RandomGhost
from drl.environment import ACTIONS
from drl.state_encoder import (
    encode_state,
    checkpoint_encoder_version
)
from drl.model import DQN

from game import Agent
from pacman import runGames
from graphicsDisplay import PacmanGraphics


class DQNPlayer(Agent):

    def __init__(self, checkpoint):
        super().__init__(index=0)

        self.model = DQN(
            *checkpoint["input_shape"],
            num_actions=len(ACTIONS)
        )

        self.model.load_state_dict(
            checkpoint["model_state_dict"]
        )

        self.model.eval()
        self.encoder_version = checkpoint_encoder_version(checkpoint)
        
    @torch.inference_mode()
    def getAction(self, state):

        obs = encode_state(state,version=self.encoder_version)

        x = torch.as_tensor(
            obs, dtype=torch.float32
        ).unsqueeze(0)

        q_values = self.model(x).squeeze(0)

        legal = state.getLegalActions(0)

        mask = torch.tensor(
            [action in legal for action in ACTIONS],
            dtype=torch.bool
        )

        q_values = q_values.masked_fill(
            ~mask, -torch.inf
        )

        action = q_values.argmax().item()

        return ACTIONS[action]


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--seed", type=int, default=10000)
    parser.add_argument("--speed", type=float, default=0.2)
    parser.add_argument("--games", type=int, default=1)

    args = parser.parse_args()

    random.seed(args.seed)

    checkpoint = torch.load(
        args.checkpoint,
        map_location="cpu",
        weights_only=True
    )

    layout = load_layout(
        checkpoint["config"]["LAYOUT"]
    )

    player = DQNPlayer(checkpoint)

    ghosts = [
        RandomGhost(i + 1)
        for i in range(layout.getNumGhosts())
    ]

    display = PacmanGraphics(
        zoom=1.5,
        frameTime=args.speed
    )

    runGames(
        layout=layout,
        pacman=player,
        ghosts=ghosts,
        display=display,
        numGames=args.games,
        record=False
    )


if __name__ == "__main__":
    main()
