# drl/random_agent.py

from drl.environment import PacmanEnv


def main():
    env = PacmanEnv("testClassic")

    for episode in range(100):

        state, info = env.reset(seed=episode)
        done = False

        while not done:
            action = env.action_space.sample(
                mask=info["action_mask"]
            )

            state, reward, terminated, truncated, info = (
                env.step(action)
            )

            done = terminated or truncated

        print(
            f"Episode {episode + 1}",
            f"Score: {info['score']}",
            f"Win: {info['win']}"
        )

    env.close()


if __name__ == "__main__":
    main()