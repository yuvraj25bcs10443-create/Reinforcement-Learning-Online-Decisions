# Reinforcement Learning & Online Decisions (`bandits`)

[![CI](https://github.com/yuvraj25bcs10443-create/Reinforcement-Learning-Online-Decisions/actions/workflows/ci.yml/badge.svg)](https://github.com/yuvraj25bcs10443-create/Reinforcement-Learning-Online-Decisions/actions/workflows/ci.yml)

Online learning and exploration-exploitation simulator implementing `EpsilonGreedy`, `UCB1`, Beta-Bernoulli `ThompsonSampling`, and disjoint ridge-matrix `LinUCB` contextual bandits.

## Verified Benchmark
| Setting | Policy | Cumulative Regret | CTR / Optimal Rate |
| :--- | :--- | :---: | :---: |
| Stationary MAB (`2000` rounds) | Random Baseline | `410.70` | `20.0%` late opt |
| Stationary MAB (`2000` rounds) | **Thompson Sampling** | **`45.54`** | **`98.0%`** late opt |
| Contextual Bandit (`2500` rounds) | Context-Blind Thompson | `797.73` | `0.5092` CTR |
| Contextual Bandit (`2500` rounds) | **LinUCB** | **`84.17`** (**`89.45%` reduction**) | **`0.7752`** CTR (`80.96%` late opt) |

## Quickstart
```bash
pip install -r requirements.txt
pytest -v
PYTHONPATH=src python -m bandits.benchmark
```
