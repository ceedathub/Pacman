"""Inference-time fusion of the group's heuristic and a trained Q network."""
import math

from drl.framework import Directions
from game import Agent
from searchAgents import HeuristicAgent

# The checkpoint output order must remain identical to PacmanEnv.ACTIONS.
ACTION_ORDER = (
    Directions.NORTH, Directions.SOUTH, Directions.WEST,
    Directions.EAST, Directions.STOP,
)


def normalize_scores(scores):
    """Map finite scores to [0, 1]; a constant vector contains no preference."""
    if not scores or any(not math.isfinite(value) for value in scores.values()):
        raise ValueError("Scores must be nonempty and finite.")
    low, high = min(scores.values()), max(scores.values())
    if high == low:
        return dict.fromkeys(scores, 0.0)
    return {action: (value - low) / (high - low) for action, value in scores.items()}


def select_hybrid_action(heuristic_scores, q_scores, alpha=0.5, safety="max"):
    """Prefer surviving actions, then blend normalized heuristic and Q scores.

    alpha is the Q-network weight. With safety='max', alpha=0 exactly
    reproduces the original lexicographic heuristic (including ties).
    alpha=1 still applies the survival filter; pure DQN is a separate baseline.
    """
    if not math.isfinite(alpha) or not 0 <= alpha <= 1:
        raise ValueError("alpha must be in [0, 1].")
    if safety not in ("max", "immediate"):
        raise ValueError("safety must be 'max' or 'immediate'.")
    if not heuristic_scores or set(heuristic_scores) != set(q_scores):
        raise ValueError("Heuristic and Q scores must cover the same legal actions.")
    if any(not math.isfinite(value) for _, value in heuristic_scores.values()):
        raise ValueError("Non-finite heuristic scores.")
    if any(not math.isfinite(value) for value in q_scores.values()):
        raise ValueError("Non-finite Q scores.")

    best_survival = max(survival for survival, _ in heuristic_scores.values())
    if safety == "max":
        candidates = [
            action for action, (survival, _) in heuristic_scores.items()
            if survival == best_survival
        ]
    else:
        # Only exclude predicted immediate-death actions when an alternative exists.
        candidates = [
            action for action, (survival, _) in heuristic_scores.items()
            if survival > 0
        ] or list(heuristic_scores)

    h = normalize_scores({action: heuristic_scores[action][1] for action in candidates})
    q = normalize_scores({action: q_scores[action] for action in candidates})
    return max(candidates, key=lambda action: (1.0 - alpha) * h[action] + alpha * q[action])


class CheckpointPolicy(Agent):
    """Greedy, legal-action Q-network inference; no optimization or training."""

    def __init__(self, checkpoint, device="cpu"):
        super().__init__(index=0)
        import torch
        from drl.model import DQN
        from drl.state_encoder import checkpoint_encoder_version, encode_state

        self.torch = torch
        self.device = torch.device(device)
        self.encode_state = encode_state
        self.encoder_version = checkpoint_encoder_version(checkpoint)
        self.input_shape = tuple(checkpoint["input_shape"])
        self.model = DQN(*self.input_shape, num_actions=len(ACTION_ORDER)).to(self.device)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.eval()

    def score_actions(self, state):
        legal = set(state.getLegalActions(0))
        if not legal:
            raise ValueError("No legal actions.")
        obs = self.encode_state(state, version=self.encoder_version)
        if tuple(obs.shape) != self.input_shape:
            raise ValueError("Checkpoint input shape does not match this board.")
        with self.torch.inference_mode():
            tensor = self.torch.as_tensor(
                obs, dtype=self.torch.float32, device=self.device
            ).unsqueeze(0)
            values = self.model(tensor).squeeze(0).cpu().tolist()
        scores = {a: values[i] for i, a in enumerate(ACTION_ORDER) if a in legal}
        if any(not math.isfinite(value) for value in scores.values()):
            raise ValueError("Non-finite Q scores.")
        return scores

    def getAction(self, state):
        scores = self.score_actions(state)
        return max(scores, key=scores.get)


class HybridAgent(Agent):
    """Keep the team's heuristic intact and refine its decisions using DDQN."""

    def __init__(self, q_policy, alpha=0.5, safety="max"):
        super().__init__(index=0)
        if not math.isfinite(alpha) or not 0 <= alpha <= 1:
            raise ValueError("alpha must be in [0, 1].")
        if safety not in ("max", "immediate"):
            raise ValueError("Invalid safety mode.")
        self.q_policy = q_policy
        self.alpha = alpha
        self.safety = safety
        self.heuristic = None

    def registerInitialState(self, state):
        self.heuristic = HeuristicAgent()
        if not hasattr(self.heuristic, "score_actions"):
            raise RuntimeError("Run python tools/enable_hybrid_scores.py first.")
        self.heuristic.registerInitialState(state)

    def getAction(self, state):
        if self.heuristic is None:
            raise RuntimeError("Call registerInitialState once at the start of each game.")
        # The heuristic updates its 12-position history here, exactly once per move.
        heuristic_scores = self.heuristic.score_actions(state)
        q_scores = self.q_policy.score_actions(state)
        return select_hybrid_action(heuristic_scores, q_scores, self.alpha, self.safety)
