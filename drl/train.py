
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

from drl.validation import validate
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
def save_checkpoint(
    agent, path, episode, step,
    obs_shape, args, full=False
):

    checkpoint = {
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
    }

    if full:
        checkpoint["replay_buffer"] = (
            agent.memory.state_dict()
        )

        checkpoint["random_state"] = random.getstate()
        checkpoint["torch_rng_state"] = torch.get_rng_state()

        if agent.device.type == "cuda":
            checkpoint["cuda_rng_state"] = (
                torch.cuda.get_rng_state_all()
            )

    path = Path(path)
    temp_path = path.with_suffix(".tmp")

    torch.save(checkpoint, temp_path)
    temp_path.replace(path)


def load_checkpoint(agent, path, obs_shape, args):

    checkpoint = torch.load(
        path,
        map_location="cpu",
        weights_only=True
    )

    if tuple(checkpoint["input_shape"]) != tuple(obs_shape):
        raise ValueError("Incompatible input shape")

    saved_config = checkpoint["config"]

    if saved_config.get("ENCODER_VERSION", 1) != config.ENCODER_VERSION:
        raise ValueError("Incompatible encoder version")

    # Old checkpoints use ordinary DQN and unscaled rewards.
    for key, default in (("DOUBLE_DQN", False), ("REWARD_SCALE", 1.0)):
        if saved_config.get(key, default) != getattr(config, key):
            raise ValueError(f"Incompatible config: {key}")
    
    keys = [
        "LAYOUT",
        "MAX_STEPS",
        "SEED",
        "GAMMA",
        "LEARNING_RATE",
        "BATCH_SIZE",
        "BUFFER_SIZE",
        "EPSILON_START",
        "EPSILON_END",
        "EPSILON_DECAY_STEPS",
        "TRAIN_FREQUENCY",
        "TARGET_UPDATE_INTERVAL"
    ]

    for key in keys:
        if saved_config[key] != getattr(config, key):
            raise ValueError(
                f"Incompatible config: {key}"
            )

    if saved_config["WARMUP_STEPS"] != args.warmup_steps:
        raise ValueError("Incompatible warmup steps")

    agent.policy_net.load_state_dict(
        checkpoint["model_state_dict"]
    )

    agent.target_net.load_state_dict(
        checkpoint["target_state_dict"]
    )

    agent.optimizer.load_state_dict(
        checkpoint["optimizer_state_dict"]
    )

    agent.train_steps = checkpoint["train_steps"]

    if "replay_buffer" in checkpoint:

        agent.memory.load_state_dict(
            checkpoint["replay_buffer"]
        )

        print("Replay Buffer restored:", len(agent.memory))

    else:
        print("Legacy checkpoint: Replay Buffer is empty.")

    if "random_state" in checkpoint:
        random.setstate(checkpoint["random_state"])

    if "torch_rng_state" in checkpoint:
        torch.set_rng_state(checkpoint["torch_rng_state"])

    if (
        agent.device.type == "cuda"
        and "cuda_rng_state" in checkpoint
        and len(checkpoint["cuda_rng_state"])
            == torch.cuda.device_count()
    ):
        torch.cuda.set_rng_state_all(
            checkpoint["cuda_rng_state"]
        )

    start_episode = checkpoint["episode"] + 1
    global_step = checkpoint["global_step"]

    print("Checkpoint loaded:", path)
    print("Resume from episode:", start_episode)
    print("Global step:", global_step)
    print("Training updates:", agent.train_steps)

    return start_episode, global_step



def train(args):

    set_seed(config.SEED)

    # Initialize environment
    env = PacmanEnv(
        layout_name=config.LAYOUT,
        max_steps=config.MAX_STEPS,
        encoder_version=config.ENCODER_VERSION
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
        device=args.device,
        double_dqn=config.DOUBLE_DQN,
        reward_scale=config.REWARD_SCALE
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
    start_episode = 1

    if args.resume:

        start_episode, global_step = load_checkpoint(
            agent,
            args.resume,
            obs_shape,
            args
    )

    if start_episode > args.episodes:
        raise ValueError(
            "Target episodes must exceed checkpoint episode"
        )

    recent_scores = deque(maxlen=100)
    recent_wins = deque(maxlen=100)

    # Validation tracking
    best_key = None

    validation_path = run_dir / "validation.csv"

    with open(
        validation_path,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.writer(file)

        writer.writerow([
            "episode",
            "global_step",
            "wins",
            "win_rate",
            "avg_score",
            "avg_steps",
            "is_best"
        ])

    
    def run_validation(episode):

        nonlocal best_key

        metrics = validate(
            model=agent.policy_net,
            layout_name=config.LAYOUT,
            max_steps=config.MAX_STEPS,
            episodes=config.VALIDATION_EPISODES,
            seed=config.VALIDATION_SEED,
            device=agent.device,
            encoder_version=config.ENCODER_VERSION
        )

        win_rate = metrics["win_rate"]
        avg_score = metrics["avg_score"]

        current_key = (win_rate, avg_score)

        is_best = (
            best_key is None
            or current_key > best_key
        )

        if is_best:

            save_checkpoint(
                agent,
                checkpoint_dir / "dqn_best.pt",
                episode,
                global_step,
                obs_shape,
                args
            )

            best_key = current_key

            print(
                "[VALIDATION] New best checkpoint saved!",
                flush=True
            )

        with open(
            validation_path,
            "a",
            newline="",
            encoding="utf-8"
        ) as file:

            writer = csv.writer(file)

            writer.writerow([
                episode,
                global_step,
                metrics["wins"],
                win_rate,
                avg_score,
                metrics["avg_steps"],
                int(is_best)
            ])

        print(
            f"[VALIDATION] Episode {episode} | "
            f"Win Rate: {win_rate:.2f}% | "
            f"Avg Score: {avg_score:.2f} | "
            f"Best Win Rate: {best_key[0]:.2f}%",
            flush=True
        )

    
    print("Device:", agent.device)
    print("Layout:", config.LAYOUT)
    print("Observation shape:", obs_shape)
    print("Episodes:", args.episodes)
    print("Algorithm:", "Double DQN" if agent.double_dqn else "DQN")
    print("Reward scale:", agent.reward_scale)
    print("Learning rate:", config.LEARNING_RATE)
    print("Training started!")
 
    try:
        # Evaluate the initial or resumed model
        run_validation(start_episode - 1)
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
                "train_steps",
                "mean_abs_q",
                "mean_abs_td_error"
            ])

            # Training loop
            for episode in range(start_episode, args.episodes + 1):
                state, info = env.reset(
                    seed=config.SEED + episode - 1
                )

                done = False
                episode_reward = 0.0
                episode_steps = 0
                losses = []
                q_stats = []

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
                    if (global_step >= args.warmup_steps and len(agent.memory) >= max(args.warmup_steps,config.BATCH_SIZE) and global_step % config.TRAIN_FREQUENCY == 0):
                        loss = agent.update()

                        if loss is not None:

                            if not math.isfinite(loss):
                                raise RuntimeError(
                                    "Non-finite loss detected"
                                )

                            losses.append(loss)
                            q_stats.append(agent.last_q_stats)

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

                mean_abs_q, mean_abs_td_error = (
                    np.mean(q_stats, axis=0).tolist()
                    if q_stats else (None, None)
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
                    agent.train_steps,
                    mean_abs_q,
                    mean_abs_td_error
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

                # Full checkpoint includes replay and RNG; avoid writing it every episode.
                if (
                    episode % config.LATEST_SAVE_INTERVAL == 0
                    or episode == args.episodes
                ):
                    save_checkpoint(
                        agent,
                        checkpoint_dir / "dqn_latest.pt",
                        episode,
                        global_step,
                        obs_shape,
                        args,
                        full=True
                    )
                # Periodic validation
                if (episode % config.VALIDATION_INTERVAL == 0 or episode == args.episodes):
                    run_validation(episode)
                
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
    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help="Path to checkpoint for resuming training"
    )
    
    args = parser.parse_args()

    train(args)
