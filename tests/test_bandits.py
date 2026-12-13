"""Tests for MAB policies and LinUCB contextual bandit regret reduction."""

from bandits.benchmark import run_benchmark


def test_mab_and_linucb_benchmarks():
    metrics = run_benchmark()
    mab = metrics["stationary_mab_2000_rounds"]
    assert mab["thompson_sampling"]["cumulative_regret"] < mab["random_baseline"]["cumulative_regret"]
    assert mab["ucb1"]["cumulative_regret"] < mab["random_baseline"]["cumulative_regret"]

    ctx = metrics["contextual_bandit_2500_rounds"]
    assert ctx["linucb"]["ctr"] > ctx["context_blind_thompson"]["ctr"]
    assert ctx["regret_reduction_vs_context_blind"] > 0.40
