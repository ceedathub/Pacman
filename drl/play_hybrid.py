"""Display the hybrid agent using the project's existing graphics runner."""
import argparse
import random

from drl.framework import RandomGhost, load_layout
from drl.hybrid_agent import CheckpointPolicy, HybridAgent
from pacman import runGames


def main():
    import torch
    from graphicsDisplay import PacmanGraphics

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--alpha", type=float, default=0.5)
    parser.add_argument("--safety", choices=["max", "immediate"], default="max")
    parser.add_argument("--games", type=int, default=1)
    parser.add_argument("--speed", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=10000)
    args = parser.parse_args()
    if args.games <= 0:
        parser.error("games must be positive")
    random.seed(args.seed)
    torch.set_num_threads(1)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    layout = load_layout(checkpoint["config"]["LAYOUT"])
    player = HybridAgent(CheckpointPolicy(checkpoint), args.alpha, args.safety)
    ghosts = [RandomGhost(i + 1) for i in range(layout.getNumGhosts())]
    runGames(
        layout=layout, pacman=player, ghosts=ghosts,
        display=PacmanGraphics(zoom=1.5, frameTime=args.speed),
        numGames=args.games, record=False,
    )


if __name__ == "__main__":
    main()
