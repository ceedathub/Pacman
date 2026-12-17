# drl/environment.py

import gymnasium as gym
import numpy as np

from drl.framework import (
    GameState, Directions, load_layout
)

from drl.state_encoder import encode_state, get_num_channels


ACTIONS = [
    Directions.NORTH,
    Directions.SOUTH,
    Directions.WEST,
    Directions.EAST,
    Directions.STOP
]


class PacmanEnv(gym.Env):

    def __init__(self, layout_name="testClassic",
             max_steps=1000, encoder_version=1):

        super().__init__()

        self.board = load_layout(layout_name)
        self.max_steps = max_steps
        self.encoder_version = encoder_version

        self.action_space = gym.spaces.Discrete(5)

        self.observation_space = gym.spaces.Box(
            low=0,
            high=1,
            shape=(
                get_num_channels(encoder_version),
                self.board.height,
                self.board.width
            ),
            dtype=np.float32
        )
    
    def action_mask(self):
        legal = self.state.getLegalActions(0)

        return np.array(
            [action in legal for action in ACTIONS],
            dtype=np.int8
        )

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        self.state = GameState()
        self.state.initialize(
            self.board,
            self.board.getNumGhosts()
        )

        self.steps = 0

        return encode_state(self.state, version=self.encoder_version), {
            "action_mask": self.action_mask()
        }

    def step(self, action):
        if not self.action_mask()[action]:
            raise ValueError("Illegal action")

        old_score = self.state.getScore()

        self.state = self.state.generateSuccessor(
            0, ACTIONS[action]
        )

        # Di chuyen lan luot tung con ma.
        for i in range(1, self.state.getNumAgents()):

            if self.state.isWin() or self.state.isLose():
                break

            legal = self.state.getLegalActions(i)

            ghost_action = self.np_random.choice(legal)

            self.state = self.state.generateSuccessor(
                i, ghost_action
            )

        self.steps += 1

        reward = self.state.getScore() - old_score

        terminated = (
            self.state.isWin() or self.state.isLose()
        )

        truncated = (
            self.steps >= self.max_steps
            and not terminated
        )

        # Tranh tich luy GameState trong bo nho.
        GameState.getAndResetExplored()

        return (
            encode_state(self.state, version=self.encoder_version),
            reward,
            terminated,
            truncated,
            {
                "action_mask": self.action_mask(),
                "score": self.state.getScore(),
                "win": self.state.isWin()
            }
        )