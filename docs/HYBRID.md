# V4 – Heuristic + Double DQN

## Design

The existing `HeuristicAgent` in `p1_search/searchAgents.py` scores each
legal action lexicographically by `(survival, value)`. The adapter script
exposes those exact scores through `score_actions(state)` and keeps the
original `getAction(state)` behavior. Call the scorer once per move because
it updates the agent's recent-position history.

`drl.hybrid_agent.HybridAgent` applies the heuristic's survival prediction
as a filter, then min-max normalizes the heuristic values and DDQN Q-values
over the remaining legal actions. It chooses the maximum of
`(1 - alpha) * normalized_heuristic + alpha * normalized_Q`.
If either vector is constant, its normalized scores are zero.

With `--safety max` only actions attaining maximal predicted survival
remain. If all actions are equally risky, all remain eligible.
`--safety immediate` excludes predicted immediate-death actions if an
alternative exists. These are predictions, not guarantees.

With maximal survival filtering, alpha=0 is equivalent to the original
heuristic (including ties). Alpha=1 still uses the safety filter and is
therefore different from the pure DDQN benchmark. No network parameters,
reward definitions or checkpoint contents are changed during inference.

## Setup (from the project root)

    python tools/enable_hybrid_scores.py
    python -m unittest discover -s tests -v

The setup script makes only a small, idempotent refactor to
HeuristicAgent in the reviewed source version. If its expected source
patterns do not match, it stops without modifying the file. Review the
diff before committing.

## Experiments

First choose alpha on the validation seed range. Keep the existing
checkpoint and use its own encoder and layout metadata.

    python -m drl.benchmark_hybrid --checkpoint checkpoints/20261217_091448_040582/dqn_best.pt --episodes 100 --seed 1000000 --modes heuristic dqn hybrid --alphas 0.25 0.5 0.75 1.0 --output results/hybrid_tune_small.csv

Choose the hybrid variant by validation win rate, using average game score
to break ties. Do not select alpha on held-out test results.
If necessary, try `--safety immediate` on validation with a different output
path. Include both the pure heuristic and pure DDQN baselines.

Example held-out comparison if alpha=0.5 was selected:

    python -m drl.benchmark_hybrid --checkpoint checkpoints/20261217_091448_040582/dqn_best.pt --episodes 200 --seed 2000000 --modes random heuristic dqn hybrid --alphas 0.5 --output results/hybrid_test_small.csv

Use the selected alpha and safety mode, not necessarily the example.
All agents share the environment, map, ghost policy, seed range and
episode limit. Inference uses greedy actions (no exploration). Random
Pacman uses its own RNG. Different decisions can cause different ghost
trajectories, even with the same seeds. Results include per-game records
and a summary CSV. Existing output files are protected against overwrite.
Benchmark CPU inference defaults to one PyTorch thread; measure latency
under consistent hardware/settings.

Use a fresh held-out seed range (e.g., 3000000) for further confirmation
after development decisions are finalized.

To display the hybrid:

    python -m drl.play_hybrid --checkpoint checkpoints/20261217_091448_040582/dqn_best.pt --alpha 0.5 --games 3

The graphical demo uses the project's original game runner and is not the
controlled statistical benchmark.

## Limitations

This version fuses two already-built agents at inference time. It does not
train the heuristic or learn alpha through reinforcement learning. Hard
survival filtering may be overly conservative. The checkpoint is specific
to its trained layout/observation dimensions; it does not provide
cross-map generalization. Compare the hybrid with both constituent agents
before claiming an improvement.
