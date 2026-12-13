"""Multi-armed and contextual bandit algorithms: Epsilon-Greedy, UCB1, Thompson Sampling, LinUCB."""

from __future__ import annotations

import numpy as np


class EpsilonGreedy:
    """Epsilon-greedy multi-armed bandit with incremental sample-average updates."""

    def __init__(self, n_arms: int, epsilon: float = 0.1, seed: int = 42) -> None:
        self.n_arms = n_arms
        self.epsilon = epsilon
        self.rng = np.random.default_rng(seed)
        self.counts = np.zeros(n_arms, dtype=int)
        self.values = np.zeros(n_arms, dtype=float)

    def select_arm(self) -> int:
        if self.rng.random() < self.epsilon:
            return int(self.rng.integers(0, self.n_arms))
        return int(np.argmax(self.values))

    def update(self, arm: int, reward: float) -> None:
        self.counts[arm] += 1
        n = self.counts[arm]
        self.values[arm] += (reward - self.values[arm]) / n


class UCB1:
    """Upper Confidence Bound (UCB1) multi-armed bandit."""

    def __init__(self, n_arms: int, c: float = 1.4) -> None:
        self.n_arms = n_arms
        self.c = c
        self.counts = np.zeros(n_arms, dtype=int)
        self.values = np.zeros(n_arms, dtype=float)
        self.total_steps = 0

    def select_arm(self) -> int:
        for arm in range(self.n_arms):
            if self.counts[arm] == 0:
                return arm
        bonus = self.c * np.sqrt(np.log(self.total_steps) / self.counts)
        return int(np.argmax(self.values + bonus))

    def update(self, arm: int, reward: float) -> None:
        self.total_steps += 1
        self.counts[arm] += 1
        n = self.counts[arm]
        self.values[arm] += (reward - self.values[arm]) / n


class ThompsonSampling:
    """Beta-Bernoulli Thompson Sampling bandit."""

    def __init__(self, n_arms: int, alpha0: float = 1.0, beta0: float = 1.0, seed: int = 42) -> None:
        self.n_arms = n_arms
        self.alpha = np.full(n_arms, alpha0, dtype=float)
        self.beta = np.full(n_arms, beta0, dtype=float)
        self.rng = np.random.default_rng(seed)

    def select_arm(self) -> int:
        samples = self.rng.beta(self.alpha, self.beta)
        return int(np.argmax(samples))

    def update(self, arm: int, reward: float) -> None:
        self.alpha[arm] += reward
        self.beta[arm] += 1.0 - reward


class LinUCB:
    """Disjoint LinUCB contextual bandit with ridge regression confidence ellipsoids."""

    def __init__(self, n_arms: int, d_features: int, alpha: float = 0.8) -> None:
        self.n_arms = n_arms
        self.d = d_features
        self.alpha = alpha
        self.a_mats = [np.eye(d_features, dtype=float) for _ in range(n_arms)]
        self.b_vecs = [np.zeros(d_features, dtype=float) for _ in range(n_arms)]

    def select_arm(self, context: np.ndarray) -> int:
        x = np.asarray(context, dtype=float)
        scores = np.empty(self.n_arms, dtype=float)
        for arm in range(self.n_arms):
            a_inv = np.linalg.inv(self.a_mats[arm])
            theta = a_inv @ self.b_vecs[arm]
            uncertainty = float(np.sqrt(x @ a_inv @ x))
            scores[arm] = float(theta @ x) + self.alpha * uncertainty
        return int(np.argmax(scores))

    def update(self, arm: int, context: np.ndarray, reward: float) -> None:
        x = np.asarray(context, dtype=float)
        self.a_mats[arm] += np.outer(x, x)
        self.b_vecs[arm] += reward * x
