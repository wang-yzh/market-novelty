from __future__ import annotations
import numpy as np
from dataclasses import dataclass
from agents import QAgent, Rollout

@dataclass
class AlphaNicheElite:
    agent: QAgent
    score: float
    regime_scores: dict[str, float]
    descriptor: tuple[int, ...]
    activity: float = 1.0 # 1.0 = normal, increases when niche is stagnant

class EcologyV2Archive:
    """
    V2.1: Advanced Ecology Archive.
    Features: 
    1. Regime Protection
    2. Stagnation Detection (Activity multiplier)
    """
    def __init__(self, max_cells: int = 128, max_per_cell: int = 3):
        self.max_cells = max_cells
        self.max_per_cell = max_per_cell
        self.cells: dict[tuple[int, ...], list[AlphaNicheElite]] = {}
        self.niche_history: dict[tuple[int, ...], float] = {}

    def add(self, agent: QAgent, rollout: Rollout, score: float, regime: str, max_steps: int) -> None:
        descriptor = self._behavior_descriptor(rollout, regime, max_steps)
        elites = self.cells.setdefault(descriptor, [])
        
        # Stagnation check
        prev_best = self.niche_history.get(descriptor, -999.0)
        if score > prev_best:
            self.niche_history[descriptor] = score
            activity = 0.8 # Niche is improving, cool down mutation
        else:
            activity = 1.3 # Niche is stuck, crank up mutation
            
        crowding_factor = 1.0 + (len(elites) / self.max_per_cell) * 0.15
        effective_score = score / crowding_factor
        
        elites.append(AlphaNicheElite(agent.clone(), effective_score, {regime: score}, descriptor, activity))
        elites.sort(key=lambda e: e.score, reverse=True)
        del elites[self.max_per_cell :]
        self._trim_cells()

    def sample_with_activity(self, rng: np.random.Generator, count: int) -> list[tuple[QAgent, float]]:
        """Returns agents and their suggested mutation scale."""
        all_elites = [e for cell in self.cells.values() for e in cell]
        if not all_elites: return []
        samples = []
        for _ in range(count):
            e = all_elites[int(rng.integers(len(all_elites)))]
            samples.append((e.agent.clone(), e.activity))
        return samples

    def _behavior_descriptor(self, rollout: Rollout, regime: str, max_steps: int) -> tuple[int, int, int]:
        # Compact 3D Descriptor: [Regime_ID, Direction_ID, Frequency_ID]
        regime_map = {"BULL": 0, "BEAR": 1, "SHAKE": 2, "STABLE": 3}
        regime_id = regime_map.get(regime, 4)
        
        actions = np.array(rollout.actions)
        longs = np.sum(actions == 1)
        shorts = np.sum(actions == 2)
        
        direction_id = 0 # Neutral
        if longs > shorts * 1.8: direction_id = 1 # Long Bias
        elif shorts > longs * 1.8: direction_id = 2 # Short Bias
        
        # Activity: 0 (Low frequency), 1 (Medium), 2 (High)
        turnover = len(actions) / max_steps
        freq_id = 0 if turnover < 0.05 else (1 if turnover < 0.15 else 2)
        
        return (regime_id, direction_id, freq_id)

    def sample(self, rng: np.random.Generator, count: int) -> list[QAgent]:
        elites = [e for cell in self.cells.values() for e in cell]
        if not elites: return []
        return [elites[int(rng.integers(len(elites)))].agent.clone() for _ in range(count)]

    def best_by_regime(self, regime: str, count: int) -> list[QAgent]:
        """Specific retrieval of experts for a given market condition."""
        regime_map = {"BULL": 0, "BEAR": 1, "SHAKE": 2, "STABLE": 3}
        r_id = regime_map.get(regime, 4)
        relevant_elites = []
        for desc, elites in self.cells.items():
            if desc[0] == r_id:
                relevant_elites.extend(elites)
        relevant_elites.sort(key=lambda e: e.score, reverse=True)
        return [e.agent.clone() for e in relevant_elites[:count]]

    def _trim_cells(self) -> None:
        while len(self.cells) > self.max_cells:
            # Drop the niche with the lowest 'Max Fitness'
            weakest_key = min(self.cells, key=lambda k: max(e.score for e in self.cells[k]))
            del self.cells[weakest_key]

    def __len__(self) -> int:
        return len(self.cells)
