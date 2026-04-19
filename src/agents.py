from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Rollout:
    states: list[int]
    positions: list[tuple[int, int]]
    actions: list[int]
    rewards: list[float]
    success: bool
    steps: int
    total_reward: float


class QAgent:
    def __init__(
        self,
        n_states: int,
        n_actions: int,
        rng: np.random.Generator,
        alpha: float = 0.25,
        gamma: float = 0.96,
    ):
        self.q = np.zeros((n_states, n_actions), dtype=np.float64)
        self.alpha = alpha
        self.gamma = gamma
        self.rng = rng

    def clone(self) -> "QAgent":
        child_seed = int(self.rng.integers(0, np.iinfo(np.uint32).max))
        child = QAgent(
            self.q.shape[0],
            self.q.shape[1],
            np.random.default_rng(child_seed),
            self.alpha,
            self.gamma,
        )
        child.q = self.q.copy()
        return child

    def clone_with_seed(self, seed: int) -> "QAgent":
        child = QAgent(self.q.shape[0], self.q.shape[1], np.random.default_rng(seed), self.alpha, self.gamma)
        child.q = self.q.copy()
        return child

    def act(self, state: int, epsilon: float, confidence: float = 0.0) -> int:
        if self.rng.random() < epsilon:
            return int(self.rng.integers(self.q.shape[1]))
        
        q_row = self.q[state]
        best_idx = int(np.argmax(q_row))
        # Confidence Gating: action 0 is HOLD
        if confidence > 0 and (q_row[best_idx] - q_row[0] < confidence):
            return 0
        return best_idx

    def update(
        self,
        state: int,
        action: int,
        reward: float,
        next_state: int,
        done: bool,
    ) -> None:
        target = reward
        if not done:
            target += self.gamma * np.max(self.q[next_state])
        self.q[state, action] += self.alpha * (target - self.q[state, action])

    def mutate(self, scale: float = 0.05, rate: float = 0.05) -> None:
        mask = self.rng.random(self.q.shape) < rate
        self.q[mask] += self.rng.normal(0, scale, size=np.count_nonzero(mask))


def crossover(parent_a: QAgent, parent_b: QAgent, rng: np.random.Generator) -> QAgent:
    child = parent_a.clone()
    mask = rng.random(child.q.shape) < 0.5
    child.q[mask] = parent_b.q[mask]
    return child


def run_episode(
    env,
    agent: QAgent,
    epsilon: float,
    train: bool,
    novelty_bonus=None,
) -> Rollout:
    state = env.reset()
    states = [state]
    raw_position = getattr(env, "position", None)
    start_position = (0, 0) if raw_position is None else (int(raw_position[0]), int(raw_position[1]))
    positions: list[tuple[int, int]] = [start_position]
    actions: list[int] = []
    rewards: list[float] = []
    success = False

    while True:
        # Note: in training scripts we might pass confidence, 
        # but for backward compatibility it defaults to 0
        action = agent.act(state, epsilon)
        next_state, reward, done, info = env.step(action)
        if novelty_bonus is not None:
            try:
                reward += float(novelty_bonus(next_state, info.get("position", (0, 0))))
            except TypeError:
                reward += float(novelty_bonus(info.get("position", (0, 0))))
        if train:
            agent.update(state, action, reward, next_state, done)
        actions.append(action)
        rewards.append(reward)
        states.append(next_state)
        position = info.get("position", (0, 0))
        positions.append((int(position[0]), int(position[1])))
        state = next_state
        success = bool(info.get("success", False))
        if done:
            break

    return Rollout(
        states=states,
        positions=positions,
        actions=actions,
        rewards=rewards,
        success=success,
        steps=len(actions),
        total_reward=float(np.sum(rewards)),
    )
