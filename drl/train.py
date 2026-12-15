
# drl/train.py

import argparse
import csv
import math
import random
from collections import deque
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

from drl import config
from drl.environment import PacmanEnv
from drl.agent import DQNAgent


# Set random seeds
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# Linear epsilon decay
def get_epsilon(step, warmup_steps):

    progress = min(
        max(step - warmup_steps, 0)
        / config.EPSILON_DECAY_STEPS,
        1.0
    )

    return (
        config.EPSILON_START
        + progress * (
            config.EPSILON_END
            - config.EPSILON_START
        )
    )


# Save model checkpoint
def save_checkpoint(agent, path, episode, step, obs_shape, args):

    torch.save(
        {
            "episode": episode,
            "global_step": step,
            "train_steps": agent.train_steps,

            "model_state_dict":
                agent.policy_net.state_dict(),

            "target_state_dict":
                agent.target_net.state_dict(),

            "optimizer_state_dict":
                agent.optimizer.state_dict(),

            "input_shape": obs_shape,

            "config": {
                **{
                    key: value
                    for key, value in vars(config).items()
                    if key.isupper()
                },
                "EPISODES": args.episodes,
                "WARMUP_STEPS": args.warmup_steps,
                "DEVICE": str(agent.device)
            }
        },
        path
    )


def train(args):

    set_seed(config.SEED)

    # Initialize environment
    env = PacmanEnv(
        layout_name=config.LAYOUT,
        max_steps=config.MAX_STEPS
    )

    state, info = env.reset(seed=config.SEED)
    obs_shape = state.shape

    # Initialize DQN Agent
    agent = DQNAgent(
        input_shape=obs_shape,
        num_actions=env.action_space.n,
        lr=config.LEARNING_RATE,
        gamma=config.GAMMA,
        batch_size=config.BATCH_SIZE,
        buffer_capacity=config.BUFFER_SIZE,
        target_update=config.TARGET_UPDATE_INTERVAL,
        device=args.device
    )

    # Create output directories
    run_id = datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    run_dir = Path("runs") / run_id
    checkpoint_dir = Path(config.CHECKPOINT_DIR) / run_id

    run_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    # Track training progress
    global_step = 0

    recent_scores = deque(maxlen=100)
    recent_wins = deque(maxlen=100)

    print("Device:", agent.device)
    print("Layout:", config.LAYOUT)
    print("Observation shape:", obs_shape)
    print("Episodes:", args.episodes)
    print("Training started!")

    try:

        with open(
            run_dir / "training.csv",
            "w",
            newline="",
            encoding="utf-8"
        ) as log_file:

            writer = csv.writer(log_file)

            writer.writerow([
                "episode",
                "global_step",
                "episode_steps",
                "score",
                "total_reward",
                "win",
                "terminated",
                "truncated",
                "epsilon",
                "mean_loss",
                "avg_score_100",
                "win_rate_100",
                "train_steps"
            ])

            # Training loop
            for episode in range(1, args.episodes + 1):

                state, info = env.reset(
                    seed=config.SEED + episode - 1
                )

                done = False
                episode_reward = 0.0
                episode_steps = 0
                losses = []

                while not done:

                    # 1. Calculate epsilon
                    epsilon = get_epsilon(
                        global_step,
                        args.warmup_steps
                    )

                    # 2. Select action
                    action = agent.select_action(
                        state,
                        info["action_mask"],
                        epsilon
                    )

                    # 3. Interact with environment
                    (
                        next_state,
                        reward,
                        terminated,
                        truncated,
                        next_info
                    ) = env.step(action)

                    # 4. Store experience
                    agent.remember(
                        state,
                        action,
                        reward,
                        next_state,
                        terminated,
                        next_info["action_mask"]
                    )

                    global_step += 1
                    episode_steps += 1
                    episode_reward += reward

                    # 5. Update neural network
                    if (
                        global_step >= args.warmup_steps
                        and global_step
                        % config.TRAIN_FREQUENCY == 0
                    ):
                        loss = agent.update()

                        if loss is not None:

                            if not math.isfinite(loss):
                                raise RuntimeError(
                                    "Non-finite loss detected"
                                )

                            losses.append(loss)

                    # 6. Move to next state
                    state = next_state
                    info = next_info

                    done = terminated or truncated

                # Episode statistics
                score = float(info["score"])
                win = int(info["win"])

                recent_scores.append(score)
                recent_wins.append(win)

                avg_score = float(
                    np.mean(recent_scores)
                )

                win_rate = float(
                    np.mean(recent_wins) * 100
                )

                mean_loss = (
                    float(np.mean(losses))
                    if losses else None
                )

                # Write CSV log
                writer.writerow([
                    episode,
                    global_step,
                    episode_steps,
                    score,
                    episode_reward,
                    win,
                    terminated,
                    truncated,
                    epsilon,
                    mean_loss,
                    avg_score,
                    win_rate,
                    agent.train_steps
                ])

                log_file.flush()

                # Print training progress
                if (
                    episode == 1
                    or episode % config.LOG_INTERVAL == 0
                    or episode == args.episodes
                ):

                    loss_text = (
                        f"{mean_loss:.4f}"
                        if mean_loss is not None
                        else "N/A"
                    )

                    print(
                        f"Episode {episode}/{args.episodes} | "
                        f"Steps: {global_step} | "
                        f"Updates: {agent.train_steps} | "
                        f"Score: {score:.1f} | "
                        f"Avg Score: {avg_score:.1f} | "
                        f"Win Rate: {win_rate:.1f}% | "
                        f"Epsilon: {epsilon:.3f} | "
                        f"Loss: {loss_text}",
                        flush=True
                    )

                # Periodic checkpoint
                if episode % config.SAVE_INTERVAL == 0:

                    save_checkpoint(
                        agent,
                        checkpoint_dir / f"dqn_{episode}.pt",
                        episode,
                        global_step,
                        obs_shape,
                        args
                    )

        # Save final model
        save_checkpoint(
            agent,
            checkpoint_dir / "dqn_final.pt",
            args.episodes,
            global_step,
            obs_shape,
            args
        )

        print("Training completed!")
        print("Total updates:", agent.train_steps)
        print("Logs:", run_dir)
        print("Checkpoints:", checkpoint_dir)

        if agent.train_steps == 0:
            print("WARNING: No training updates performed.")

    finally:
        env.close()


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--episodes",
        type=int,
        default=config.EPISODES
    )

    parser.add_argument(
        "--warmup-steps",
        type=int,
        default=config.WARMUP_STEPS
    )

    parser.add_argument(
        "--device",
        choices=["cpu", "cuda"],
        default=config.DEVICE
    )

    args = parser.parse_args()

    train(args)
