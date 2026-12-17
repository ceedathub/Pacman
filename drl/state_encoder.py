
# drl/state_encoder.py

import numpy as np

from drl.framework import Directions


ENCODER_CHANNELS = {
    1: 6,
    2: 11
}

GHOST_DIRECTION_CHANNELS = {
    Directions.NORTH: 6,
    Directions.SOUTH: 7,
    Directions.WEST: 8,
    Directions.EAST: 9,
    Directions.STOP: 10
}


def get_num_channels(version):
    if version not in ENCODER_CHANNELS:
        raise ValueError("Unsupported encoder version")

    return ENCODER_CHANNELS[version]


def checkpoint_encoder_version(checkpoint):

    version = checkpoint["config"].get(
        "ENCODER_VERSION", 1
    )

    if get_num_channels(version) != checkpoint["input_shape"][0]:
        raise ValueError("Incompatible encoder version")

    return version


def encode_state(state, version=1):

    walls = state.getWalls()
    width = walls.width
    height = walls.height

    obs = np.zeros(
        (get_num_channels(version), height, width),
        dtype=np.float32
    )

    def mark(channel, position):
        x, y = position
        x = int(x + 0.5)
        y = int(y + 0.5)

        obs[channel, height - 1 - y, x] = 1

    # Channel 0: Walls
    for position in walls.asList():
        mark(0, position)

    # Channel 1: Pacman
    mark(1, state.getPacmanPosition())

    # Channel 2: Food
    for position in state.getFood().asList():
        mark(2, position)

    # Channels 3-4: Ghosts
    for ghost in state.getGhostStates():

        position = ghost.getPosition()

        channel = 4 if ghost.scaredTimer > 0 else 3

        mark(channel, position)

        # Channels 6-10: Ghost directions
        if version == 2:

            direction = ghost.getDirection()

            direction_channel = (
                GHOST_DIRECTION_CHANNELS[direction]
            )

            mark(direction_channel, position)

    # Channel 5: Capsules
    for position in state.getCapsules():
        mark(5, position)

    return obs
