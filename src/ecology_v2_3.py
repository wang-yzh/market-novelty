from __future__ import annotations
import numpy as np
from dataclasses import dataclass, field
from agents import QAgent, Rollout

@dataclass
class SynergyElite:
    agent: QAgent
    profit: float
    score: float
    regime: str
    descriptor: tuple[int, ...]
    trajectory: list[int] = field(default_factory=list) # Store successful states for students to learn

class EcologyV23Archive:
    """
    V2.3: The Synergistic Colony.
    Features: 
    1. Teacher-Student Sampling (Experts learn from Explorers)
    2. Metabolic Pressure (Forcing action)
    """
    def __init__(self, max_cells: int = 128, max_per_cell: int = 3):
        self.max_cells = max_cells
        self.max_per_cell = max_per_cell
        self.cells: dict[tuple[int, ...], list[SynergyElite]] = {}

    def add(self, agent: QAgent, rollout: Rollout, profit: float, regime: str, max_steps: int) -> None:
        descriptor = self._behavior_descriptor(rollout, regime, max_steps)
        elites = self.cells.setdefault(descriptor, [])
        
        # In V2.3, fitness is Profit but with a 'Discovery' bonus if they saw many states
        discovery_bonus = len(set(rollout.states)) / max_steps
        fitness = profit + 0.05 * discovery_bonus
        
        new_elite = SynergyElite(agent.clone(), profit, fitness, regime, descriptor, rollout.states)
        elites.append(new_elite)
        elites.sort(key=lambda e: e.score, reverse=True)
        del elites[self.max_per_cell :]
        self._trim_cells()

    def sample_synergistic(self, rng: np.random.Generator, count: int) -> list[tuple[QAgent, str]]:
        """Returns agents categorized as 'Teachers' (experts) or 'Scouts' (explorers)."""
        all_elites = [e for cell in self.cells.values() for e in cell]
        if not all_elites: return []
        
        samples = []
        for _ in range(count):
            e = all_elites[int(rng.integers(len(all_elites)))]
            # Tag: 40% Scouts (high mutation), 60% Experts (low mutation)
            role = "scout" if rng.random() < 0.4 else "expert"
            samples.append((e.agent.clone(), role))
        return samples

    def get_teaching_trajectories(self, count: int) -> list[list[int]]:
        """Returns the state sequences of the most successful elites."""
        all_elites = sorted([e for cell in self.cells.values() for e in cell], key=lambda e: e.profit, reverse=True)
        return [e.trajectory for e in all_elites[:count]]

    def _behavior_descriptor(self, rollout: Rollout, regime: str, max_steps: int) -> tuple[int, int, int]:
        regime_map = {"BULL": 0, "BEAR": 1, "SHAKE": 2, "STABLE": 3}
        regime_id = regime_map.get(regime, 4)
        actions = np.array(rollout.actions)
        longs = np.sum(actions == 1)
        shorts = np.sum(actions == 2)
        direction_id = 1 if longs > shorts else (2 if shorts > longs else 0)
        # Unique states seen as a density proxy
        coverage_id = min(3, int(4 * len(set(rollout.states)) / max_steps))
        return (regime_id, direction_id, coverage_id)

    def _trim_cells(self) -> None:
        while len(self.cells) > self.max_cells:
            # Heavily penalize niches that only 'Hold' (Direction 0)
            target_key = min(self.cells, key=lambda k: max(e.score for e in self.cells[k]) * (0.1 if k[1]==0 else 1.0))
            del self.cells[target_key]

    def __len__(self) -> int:
        return len(self.cells)
