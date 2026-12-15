import math
import torch

from drl.environment import PacmanEnv
from drl.agent import DQNAgent


def test_agent_update():

    env = PacmanEnv("testClassic")
    state, info = env.reset(seed=42)

    agent = DQNAgent(
        state.shape,
        num_actions=env.action_space.n,
        batch_size=8
    )

    before = [
        p.detach().clone()
        for p in agent.policy_net.parameters()
    ]

    for _ in range(32):

        action = agent.select_action(
            state,
            info["action_mask"],
            epsilon=1.0
        )

        next_state, reward, terminated, truncated, next_info = (
            env.step(action)
        )

        agent.remember(
            state,
            action,
            reward,
            next_state,
            terminated,
            next_info["action_mask"]
        )

        state, info = next_state, next_info

        if terminated or truncated:
            state, info = env.reset()

    loss = agent.update()

    assert loss is not None
    assert math.isfinite(loss)

    changed = any(
        not torch.equal(old, new)
        for old, new in zip(
            before,
            agent.policy_net.parameters()
        )
    )

    assert changed, "Network weights did not change"

    print("Loss:", loss)
    print("Weights updated:", changed)
    print("Agent training OK")

    env.close()


if __name__ == "__main__":
    test_agent_update()