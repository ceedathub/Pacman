# drl/state_encoder.py

import numpy as np


def encode_state(state):
    walls = state.getWalls()
    width = walls.width
    height = walls.height

    obs = np.zeros(
        (6, height, width),
        dtype=np.float32
    )
    # 6 channels: walls, pacman, food, ghost, scared ghost, capsule;
    def mark(channel, position):
        x, y = position
        x = int(x + 0.5)
        y = int(y + 0.5)
        obs[channel, height - 1 - y, x] = 1

    for position in walls.asList():
        mark(0, position)

    mark(1, state.getPacmanPosition())

    for position in state.getFood().asList():
        mark(2, position)

    for ghost in state.getGhostStates():
        channel = 4 if ghost.scaredTimer > 0 else 3
        mark(channel, ghost.getPosition())

    for position in state.getCapsules():
        mark(5, position)

    return obs