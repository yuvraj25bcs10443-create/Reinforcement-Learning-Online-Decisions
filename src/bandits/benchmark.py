"""Benchmarks for stationary MAB and contextual LinUCB recommendation regret."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from .policies import EpsilonGreedy, LinUCB, ThompsonSampling, UCB1


def run_mab_benchmark(rounds: int = 2000, seed: int = 42) -> dict[str, Any]:
    """Compare Random, Epsilon-Greedy, UCB1, and Thompson Sampling on a 5-arm Bernoulli MAB."""
    true_means = np.array([0.12, 0.25, 0.31, 0.48, 0.22])
    best_mean = float(np.max(true_means))
    best_arm = int(np.argmax(true_means))

    policies = {
        "epsilon_greedy": EpsilonGreedy(len(true_means), epsilon=0.1, seed=seed),
        "ucb1": UCB1(len(true_means), c=1.2),
        "thompson_sampling": ThompsonSampling(len(true_means), seed=seed),
    }

    results: dict[str, dict[str, float]] = {}
    for name, policy in policies.items():
        rng = np.random.default_rng(seed + 100)
        regret = 0.0
        reward_sum = 0.0
        late_opt = 0
        for t in range(rounds):
            arm = policy.select_arm()
            reward = float(rng.binomial(1, true_means[arm]))
            policy.update(arm, reward)
            reward_sum += reward
            regret += best_mean - float(true_means[arm])
            if t >= int(0.75 * rounds) and arm == best_arm:
                late_opt += 1
        results[name] = {
            "total_reward": round(reward_sum, 1),
            "cumulative_regret": round(regret, 2),
            "final_quarter_optimal_arm_rate": round(late_opt / (rounds * 0.25), 4),
        }

    # Random baseline
    rng = np.random.default_rng(seed + 100)
    rand_regret = 0.0
    rand_reward = 0.0
    for _ in range(rounds):
        arm = int(rng.integers(0, len(true_means)))
        reward = float(rng.binomial(1, true_means[arm]))
        rand_reward += reward
        rand_regret += best_mean - float(true_means[arm])
    results["random_baseline"] = {
        "total_reward": round(rand_reward, 1),
        "cumulative_regret": round(rand_regret, 2),
        "final_quarter_optimal_arm_rate": 0.2,
    }
    return results


def run_contextual_benchmark(rounds: int = 2500, seed: int = 42) -> dict[str, Any]:
    """Compare LinUCB against context-blind Thompson Sampling on user-feature CTR."""
    rng = np.random.default_rng(seed)
    n_arms = 4
    d = 6
    true_thetas = rng.normal(0.0, 0.9, size=(n_arms, d))

    linucb = LinUCB(n_arms=n_arms, d_features=d, alpha=0.7)
    ts_blind = ThompsonSampling(n_arms=n_arms, seed=seed)

    regret_lin = 0.0
    regret_ts = 0.0
    reward_lin = 0.0
    reward_ts = 0.0
    late_opt_lin = 0
    late_opt_ts = 0

    for t in range(rounds):
        x = rng.normal(0.0, 1.0, size=d)
        x = x / max(np.linalg.norm(x), 1e-6)
        arm_probs = 1.0 / (1.0 + np.exp(-2.2 * (true_thetas @ x)))
        oracle_prob = float(np.max(arm_probs))
        oracle_arm = int(np.argmax(arm_probs))

        a_lin = linucb.select_arm(x)
        r_lin = float(rng.binomial(1, arm_probs[a_lin]))
        linucb.update(a_lin, x, r_lin)
        reward_lin += r_lin
        regret_lin += oracle_prob - float(arm_probs[a_lin])
        if t >= int(0.75 * rounds) and a_lin == oracle_arm:
            late_opt_lin += 1

        a_ts = ts_blind.select_arm()
        r_ts = float(rng.binomial(1, arm_probs[a_ts]))
        ts_blind.update(a_ts, r_ts)
        reward_ts += r_ts
        regret_ts += oracle_prob - float(arm_probs[a_ts])
        if t >= int(0.75 * rounds) and a_ts == oracle_arm:
            late_opt_ts += 1

    return {
        "rounds": rounds,
        "linucb": {
            "ctr": round(reward_lin / rounds, 4),
            "cumulative_regret": round(regret_lin, 2),
            "final_quarter_optimal_arm_rate": round(late_opt_lin / (rounds * 0.25), 4),
        },
        "context_blind_thompson": {
            "ctr": round(reward_ts / rounds, 4),
            "cumulative_regret": round(regret_ts, 2),
            "final_quarter_optimal_arm_rate": round(late_opt_ts / (rounds * 0.25), 4),
        },
        "regret_reduction_vs_context_blind": round((regret_ts - regret_lin) / max(regret_ts, 1e-9), 4),
    }


def run_benchmark() -> dict[str, Any]:
    return {
        "stationary_mab_2000_rounds": run_mab_benchmark(),
        "contextual_bandit_2500_rounds": run_contextual_benchmark(),
    }


if __name__ == "__main__":
    summary = run_benchmark()
    print(json.dumps(summary, indent=2))
    out_path = Path(__file__).resolve().parents[2] / "benchmark_results.json"
    out_path.write_text(json.dumps(summary, indent=2) + "\n")
