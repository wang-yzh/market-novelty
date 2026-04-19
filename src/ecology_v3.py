from __future__ import annotations
import numpy as np
from dataclasses import dataclass
from agents import QAgent, Rollout

@dataclass
class InstinctElite:
    agent: QAgent
    profit: float
    novelty: float
    score: float # Weighted blend
    descriptor: tuple[int, ...]
    is_merchant: bool = False # Flag for consistently profitable agents

class EcologyV3Archive:
    """
    V3: The Survival Instinct.
    No more blind exploration. Agents must pay rent (profit) to keep their niche.
    """
    def __init__(self, max_cells: int = 128, max_per_cell: int = 2):
        self.max_cells = max_cells
        self.max_per_cell = max_per_cell
        self.cells: dict[tuple[int, ...], list[InstinctElite]] = {}

    def add(self, agent: QAgent, rollout: Rollout, profit: float, novelty: float, regime: str, max_steps: int) -> None:
        descriptor = self._behavior_descriptor(rollout, regime, max_steps)
        elites = self.cells.setdefault(descriptor, [])
        
        # BLENDED FITNESS: 70% Profit + 30% Novelty
        # In V3, we never let curiosity completely override survival.
        score = 0.7 * profit + 0.3 * (novelty * 0.1) # Scale novelty appropriately
        
        is_merchant = (profit > 0.02) # Can this agent pay rent?
        
        new_elite = InstinctElite(agent.clone(), profit, novelty, score, descriptor, is_merchant)
        elites.append(new_elite)
        
        # Priority: Profitable agents stay, then highest score
        elites.sort(key=lambda e: (e.is_merchant, e.score), reverse=True)
        
        del elites[self.max_per_cell :]
        self._trim_cells()

    def _behavior_descriptor(self, rollout: Rollout, regime: str, max_steps: int) -> tuple[int, int, int]:
        regime_map = {"BULL": 0, "BEAR": 1, "SHAKE": 2, "STABLE": 3}
        regime_id = regime_map.get(regime, 4)
        
        actions = np.array(rollout.actions)
        longs = np.sum(actions == 1)
        shorts = np.sum(actions == 2)
        direction_id = 1 if longs > shorts else (2 if shorts > longs else 0)
        
        # Volatility awareness
        vol_niche = (rollout.states[-1] // 3) % 3 if rollout.states else 0
        return (regime_id, direction_id, vol_niche)

    def sample_instinctive(self, rng: np.random.Generator, count: int) -> list[QAgent]:
        """Biased sampling: 60% probability to sample from 'Merchants' (profitable agents)."""
        all_elites = [e for cell in self.cells.values() for e in cell]
        if not all_elites: return []
        
        merchants = [e for e in all_elites if e.is_merchant]
        samples = []
        for _ in range(count):
            if merchants and rng.random() < 0.6:
                samples.append(merchants[int(rng.integers(len(merchants)))].agent.clone())
            else:
                samples.append(all_elites[int(rng.integers(len(all_elites)))].agent.clone())
        return samples

    def _trim_cells(self) -> None:
        while len(self.cells) > self.max_cells:
            # Drop niches that have no 'Merchants' first
            niche_keys = list(self.cells.keys())
            has_no_merchant = [k for k in niche_keys if not any(e.is_merchant for e in self.cells[k])]
            
            if has_no_merchant:
                target_key = has_no_merchant[0] # Just drop the first bankrupt niche
            else:
                target_key = min(self.cells, key=lambda k: max(e.score for e in self.cells[k]))
            del self.cells[target_key]

    def __len__(self) -> int:
        return len(self.cells)
