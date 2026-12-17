
# drl/validation.py

import torch

from drl.environment import PacmanEnv

def validate(model, layout_name, max_steps,
             episodes, seed, device,
             encoder_version=1):

    if episodes <= 0:
        raise ValueError("Episodes must be positive")

    env = PacmanEnv(
        layout_name=layout_name,
        max_steps=max_steps,
        encoder_version=encoder_version
    )

    scores = []
    wins = 0
    total_steps = 0

    was_training = model.training
    model.eval()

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

                    action = int(
                        q_values.argmax().item()
                    )

                    (
                        state,
                        reward,
                        terminated,
                        truncated,
                        info
                    ) = env.step(action)

                    episode_steps += 1

                    done = terminated or truncated

                scores.append(float(info["score"]))
                wins += int(info["win"])
                total_steps += episode_steps

    finally:
        env.close()
        model.train(was_training)

    return {
        "episodes": episodes,
        "wins": wins,
        "win_rate": wins / episodes * 100,
        "avg_score": sum(scores) / episodes,
        "avg_steps": total_steps / episodes
    }
