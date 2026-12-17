"""Compare random, heuristic, DDQN and hybrid in the same DRL environment."""
import argparse
import csv
from datetime import datetime
import math
from pathlib import Path
import random
import statistics
import time

from drl.hybrid_agent import ACTION_ORDER, CheckpointPolicy, HybridAgent
from searchAgents import HeuristicAgent


class RandomPlayer:
    def __init__(self, seed):
        self.rng = random.Random(seed)

    def getAction(self, state):
        return self.rng.choice(state.getLegalActions(0))


def run_episode(env, agent, seed):
    from drl.environment import ACTIONS

    if tuple(ACTIONS) != ACTION_ORDER:
        raise RuntimeError("Action order differs from the checkpoint order.")
    _, info = env.reset(seed=seed)
    if hasattr(agent, "registerInitialState"):
        agent.registerInitialState(env.state)
    steps = 0
    decision_seconds = 0.0
    terminated = truncated = False

    while not (terminated or truncated):
        start = time.perf_counter()
        action = agent.getAction(env.state)
        decision_seconds += time.perf_counter() - start
        action_id = ACTIONS.index(action)
        if not info["action_mask"][action_id]:
            raise RuntimeError("Agent selected an illegal action.")
        _, _, terminated, truncated, info = env.step(action_id)
        steps += 1

    return {
        "win": int(info["win"]),
        "score": float(info["score"]),
        "steps": steps,
        "truncated": int(truncated),
        "decision_ms": decision_seconds * 1000,
    }


def benchmark(args):
    import torch
    from drl.environment import PacmanEnv
    from drl.state_encoder import checkpoint_encoder_version

    torch.set_num_threads(args.torch_threads)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    cfg = checkpoint["config"]
    layout = cfg["LAYOUT"]
    encoder_version = checkpoint_encoder_version(checkpoint)
    env = PacmanEnv(layout_name=layout, max_steps=cfg["MAX_STEPS"],
                    encoder_version=encoder_version)

    output = Path(args.output)
    summary_path = output.with_name(output.stem + "_summary.csv")
    output.parent.mkdir(parents=True, exist_ok=True)
    # Never overwrite prior experimental results.
    if output.exists() or summary_path.exists():
        env.close()
        raise FileExistsError("Choose a new --output filename; a result already exists.")

    cases = []
    for mode in args.modes:
        if mode == "hybrid":
            cases.extend((mode, alpha) for alpha in args.alphas)
        else:
            cases.append((mode, None))

    policy = CheckpointPolicy(checkpoint, device=args.device) if any(
        mode in ("dqn", "hybrid") for mode, _ in cases
    ) else None
    print(f"Layout: {layout} | Checkpoint episode: {checkpoint['episode']} | Seed: {args.seed}")
    print(f"Episodes per case: {args.episodes} | Max steps: {cfg['MAX_STEPS']}")

    summaries = []
    fields = [
        "layout", "agent", "alpha", "safety", "seed", "win", "score",
        "steps", "truncated", "decision_ms",
    ]

    try:
        with output.open("x", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=fields)
            writer.writeheader()
            for mode, alpha in cases:
                case_rows = []
                for index in range(args.episodes):
                    seed = args.seed + index
                    if mode == "random":
                        agent = RandomPlayer(seed)
                    elif mode == "heuristic":
                        agent = HeuristicAgent()
                    elif mode == "dqn":
                        agent = policy
                    else:
                        agent = HybridAgent(policy, alpha=alpha, safety=args.safety)
                    result = run_episode(env, agent, seed)
                    row = {
                        "layout": layout, "agent": mode, "alpha": alpha,
                        "safety": args.safety if mode == "hybrid" else "",
                        "seed": seed, **result,
                    }
                    writer.writerow(row)
                    case_rows.append(row)
                    if (index + 1) % 25 == 0:
                        file.flush()
                        print(f"  {mode} alpha={alpha}: {index + 1}/{args.episodes}", flush=True)
                file.flush()
                wins = sum(r["win"] for r in case_rows)
                summary = {
                    "layout": layout, "agent": mode, "alpha": alpha,
                    "safety": args.safety if mode == "hybrid" else "",
                    "seed": args.seed, "episodes": len(case_rows),
                    "wins": wins, "win_rate": 100.0 * wins / len(case_rows),
                    "avg_score": statistics.mean(r["score"] for r in case_rows),
                    "avg_steps": statistics.mean(r["steps"] for r in case_rows),
                    "truncated": sum(r["truncated"] for r in case_rows),
                    "avg_decision_ms": sum(r["decision_ms"] for r in case_rows)
                    / sum(r["steps"] for r in case_rows),
                }
                summaries.append(summary)
                print(
                    f"{mode:9} alpha={str(alpha):4} | "
                    f"wins {wins}/{len(case_rows)} ({summary['win_rate']:.2f}%) | "
                    f"score {summary['avg_score']:.2f} | "
                    f"steps {summary['avg_steps']:.2f} | "
                    f"decision {summary['avg_decision_ms']:.3f} ms",
                    flush=True,
                )
        with summary_path.open("x", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=list(summaries[0]))
            writer.writeheader()
            writer.writerows(summaries)
    finally:
        env.close()
    print("Per-game results:", output)
    print("Summary:", summary_path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--episodes", type=int, default=200)
    parser.add_argument("--seed", type=int, default=2000000)
    parser.add_argument("--modes", nargs="+", choices=["random", "heuristic", "dqn", "hybrid"],
                        default=["random", "heuristic", "dqn", "hybrid"])
    parser.add_argument("--alphas", nargs="+", type=float, default=[0.5])
    parser.add_argument("--safety", choices=["max", "immediate"], default="max")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--torch-threads", type=int, default=1)
    parser.add_argument("--output", default=f"results/hybrid_{datetime.now():%Y%m%d_%H%M%S}.csv")
    args = parser.parse_args()
    if min(args.episodes, args.torch_threads) <= 0:
        parser.error("episodes and torch-threads must be positive")
    if args.seed < 0:
        parser.error("seed must be nonnegative")
    if any(not math.isfinite(a) or not 0 <= a <= 1 for a in args.alphas):
        parser.error("alphas must be in [0, 1]")
    if len(set(args.modes)) != len(args.modes) or len(set(args.alphas)) != len(args.alphas):
        parser.error("Repeated modes/alphas are not allowed")
    benchmark(args)


if __name__ == "__main__":
    main()
