from __future__ import annotations
import numpy as np
from dataclasses import dataclass, field
from agents import QAgent, Rollout

@dataclass
class CuriousNicheElite:
    agent: QAgent
    score: float
    novelty: float
    regime: str
    age: int = 0 # How many generations this niche BEST has stayed the same
    last_improvement: float = -999.0

class EcologyV22Archive:
    """
    V2.2: Curiosity-Driven Ecology Archive.
    Focuses on: 
    1. Exploration persistence (Stagnation = Mutation)
    2. Novelty-Score trade-off
    """
    def __init__(self, max_cells: int = 128, max_per_cell: int = 2):
        self.max_cells = max_cells
        self.max_per_cell = max_per_cell
        self.cells: dict[tuple[int, ...], list[CuriousNicheElite]] = {}

    def add(self, agent: QAgent, rollout: Rollout, score: float, novelty: float, regime: str, max_steps: int) -> None:
        descriptor = self._behavior_descriptor(rollout, regime, max_steps)
        elites = self.cells.setdefault(descriptor, [])
        
        # Stagnation tracking logic
        is_breakthrough = False
        if not elites or score > max(e.last_improvement for e in elites):
            is_breakthrough = True
            
        new_elite = CuriousNicheElite(
            agent=agent.clone(),
            score=score,
            novelty=novelty,
            regime=regime,
            age=0 if is_breakthrough else 1,
            last_improvement=score
        )
        
        # Integrated Fitness: Score (Profit/Sortino) + Exploration Value
        # Even if score is low, high novelty can keep it alive
        integrated_fitness = score + 0.12 * novelty
        new_elite.fitness = integrated_fitness
        
        elites.append(new_elite)
        elites.sort(key=lambda e: e.fitness, reverse=True)
        
        # Age update for survivors
        for e in elites:
            if not is_breakthrough: e.age += 1
            
        del elites[self.max_per_cell :]
        self._trim_cells()

    def sample_for_exploration(self, rng: np.random.Generator, count: int) -> list[tuple[QAgent, float]]:
        """Returns agents with mutation scales driven by their niche age."""
        all_elites = [e for cell in self.cells.values() for e in cell]
        if not all_elites: return []
        samples = []
        for _ in range(count):
            e = all_elites[int(rng.integers(len(all_elites)))]
            # If an elite is OLD (stagnant), its offspring gets huge mutation scale
            exploration_scale = 1.0 + (min(e.age, 10) / 5.0) 
            samples.append((e.agent.clone(), exploration_scale))
        return samples

    def _behavior_descriptor(self, rollout: Rollout, regime: str, max_steps: int) -> tuple[int, int, int]:
        regime_map = {"BULL": 0, "BEAR": 1, "SHAKE": 2, "STABLE": 3}
        regime_id = regime_map.get(regime, 4)
        
        actions = np.array(rollout.actions)
        longs = np.sum(actions == 1)
        shorts = np.sum(actions == 2)
        direction_id = 1 if longs > shorts else (2 if shorts > longs else 0)
        
        # Volatility handle from the middle of the episode
        vol_niche = (rollout.states[len(rollout.states)//2] // 3) % 3 if rollout.states else 0
        
        return (regime_id, direction_id, vol_niche)

    def _trim_cells(self) -> None:
        while len(self.cells) > self.max_cells:
            # Drop niches that are both old and have low max fitness
            weakest_key = min(self.cells, key=lambda k: max(e.fitness for e in self.cells[k]) / (1.0 + 0.1 * self.cells[k][0].age))
            del self.cells[weakest_key]

    def __len__(self) -> int:
        return len(self.cells)
