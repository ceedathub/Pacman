
# drl/evaluate.py

import argparse
import numpy as np
import torch

from drl.environment import PacmanEnv
from drl.model import DQN
from drl.state_encoder import checkpoint_encoder_version

def evaluate(checkpoint_path, episodes, seed):

    device = torch.device("cpu")

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=True
    )

    config = checkpoint["config"]

    env = PacmanEnv(
        layout_name=config["LAYOUT"],
        max_steps=config["MAX_STEPS"],
        encoder_version=checkpoint_encoder_version(checkpoint)
    )

    model = DQN(
        *checkpoint["input_shape"],
        num_actions=env.action_space.n
    ).to(device)

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.eval()

    scores = []
    wins = []
    steps = []

    try:
        with torch.inference_mode():

            for episode in range(episodes):

                state, info = env.reset(
                    seed=seed + episode
                )

                done = False
                episode_steps = 0

                while not done:

                    state_tensor = torch.as_tensor(
                        state,
                        dtype=torch.float32,
                        device=device
                    ).unsqueeze(0)

                    q_values = model(
                        state_tensor
                    ).squeeze(0)

                    mask = torch.as_tensor(
                        info["action_mask"],
                        dtype=torch.bool,
                        device=device
                    )

                    q_values = q_values.masked_fill(
                        ~mask, -torch.inf
                    )

                    action = q_values.argmax().item()

                    (
                        state,
                        reward,
                        terminated,
                        truncated,
                        info
                    ) = env.step(action)

                    episode_steps += 1
                    done = terminated or truncated

                scores.append(info["score"])
                wins.append(int(info["win"]))
                steps.append(episode_steps)

    finally:
        env.close()

    print("\n===== EVALUATION RESULTS =====")
    print("Layout:", config["LAYOUT"])
    print("Checkpoint episode:", checkpoint["episode"])
    print("Episodes:", episodes)
    print("Wins:", sum(wins))
    print(f"Win rate: {np.mean(wins)*100:.2f}%")
    print(f"Average score: {np.mean(scores):.2f}")
    print(f"Average steps: {np.mean(steps):.2f}")
    print("Max score:", max(scores))
    print("Min score:", min(scores))


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--checkpoint",
        required=True
    )

    parser.add_argument(
        "--episodes",
        type=int,
        default=200
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=10000
    )

    args = parser.parse_args()

    evaluate(
        args.checkpoint,
        args.episodes,
        args.seed
    )
