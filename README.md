# Contextual & Multi-Armed Bandit Recommender Simulator

Online decision-making & reinforcement learning simulator implementing `EpsilonGreedy`, `UCB1`, Beta-Bernoulli `ThompsonSampling`, and ridge-matrix `LinUCB` contextual bandits with cumulative regret and optimal-action benchmarks.

## Quickstart

```bash
pytest -v
PYTHONPATH=src python -m bandits.benchmark
```
