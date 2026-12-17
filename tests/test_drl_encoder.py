
import unittest
import numpy as np

from drl.environment import PacmanEnv
from drl.state_encoder import encode_state

from game import Configuration, Directions


class StateEncoderTest(unittest.TestCase):

    def test_ghost_direction(self):

        env = PacmanEnv(
            "testClassic",
            encoder_version=2
        )

        try:
            env.reset(seed=42)

            state = env.state
            ghost = state.getGhostStates()[0]
            position = ghost.getPosition()

            ghost.configuration = Configuration(
                position, Directions.NORTH
            )

            north_v1 = encode_state(state, version=1)
            north_v2 = encode_state(state, version=2)

            ghost.configuration = Configuration(
                position, Directions.SOUTH
            )

            south_v1 = encode_state(state, version=1)
            south_v2 = encode_state(state, version=2)

            # V1 cannot distinguish ghost direction
            np.testing.assert_array_equal(
                north_v1, south_v1
            )

            # V2 can distinguish ghost direction
            self.assertFalse(
                np.array_equal(north_v2, south_v2)
            )

            # Original six channels remain unchanged
            np.testing.assert_array_equal(
                north_v1, north_v2[:6]
            )

            self.assertEqual(north_v2[6].sum(), 1)
            self.assertEqual(south_v2[7].sum(), 1)

        finally:
            env.close()


if __name__ == "__main__":
    unittest.main()
