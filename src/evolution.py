from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from agents import QAgent, Rollout, crossover


@dataclass
class EvalResult:
    success_rate: float
    avg_steps: float
    stability: float
    score: float
    best_rollout: Rollout


def make_population(
    count: int,
    n_states: int,
    n_actions: int,
    rng: np.random.Generator,
) -> list[QAgent]:
    return [QAgent(n_states, n_actions, rng) for _ in range(count)]


def exploitation_score(result: EvalResult, max_steps: int) -> float:
    speed = 1.0 - min(result.avg_steps, max_steps) / max_steps
    success_gate = result.success_rate**2
    return 0.62 * success_gate + 0.28 * speed + 0.10 * result.stability


def evolve_population(
    population: list[QAgent],
    scores: list[float],
    rng: np.random.Generator,
    elite_frac: float = 0.25,
    mutation_scale: float = 0.07,
    mutation_rate: float = 0.07,
) -> list[QAgent]:
    elite_count = max(2, int(len(population) * elite_frac))
    order = np.argsort(scores)[::-1]
    elites = [population[int(i)].clone() for i in order[:elite_count]]
    next_population = [elite.clone() for elite in elites]
    while len(next_population) < len(population):
        index_a = int(rng.integers(len(elites)))
        index_b = int(rng.integers(len(elites)))
        parent_a = elites[index_a]
        parent_b = elites[index_b]
        child = crossover(parent_a, parent_b, rng)
        child.mutate(scale=mutation_scale, rate=mutation_rate)
        next_population.append(child)
    return next_population

def _stability(signatures: list[tuple[tuple[int, int], ...]]) -> float:
    if len(signatures) <= 1:
        return 1.0
    unique = len(set(signatures))
    return 1.0 - (unique - 1) / max(1, len(signatures) - 1)
