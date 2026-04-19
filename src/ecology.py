from __future__ import annotations
import numpy as np
from dataclasses import dataclass
from agents import QAgent, Rollout

@dataclass
class NicheElite:
    agent: QAgent
    score: float
    descriptor: tuple[int, ...]

class NicheArchive:
    def __init__(self, max_cells: int = 256, max_per_cell: int = 2):
        self.max_cells = max_cells
        self.max_per_cell = max_per_cell
        self.cells: dict[tuple[int, ...], list[NicheElite]] = {}

    def add(self, agent: QAgent, rollout: Rollout, score: float, max_steps: int) -> None:
        descriptor = self._behavior_descriptor(rollout, max_steps)
        elites = self.cells.setdefault(descriptor, [])
        elites.append(NicheElite(agent.clone(), score, descriptor))
        elites.sort(key=lambda e: e.score, reverse=True)
        del elites[self.max_per_cell :]
        self._trim_cells()

    def sample(self, rng: np.random.Generator, count: int) -> list[QAgent]:
        elites = [e for cell in self.cells.values() for e in cell]
        if not elites: return []
        return [elites[int(rng.integers(len(elites)))].agent.clone() for _ in range(count)]

    def best(self, count: int) -> list[QAgent]:
        elites = [e for cell in self.cells.values() for e in cell]
        elites.sort(key=lambda e: e.score, reverse=True)
        return [e.agent.clone() for e in elites[:count]]

    def _behavior_descriptor(self, rollout: Rollout, max_steps: int) -> tuple[int, int, int, int]:
        # Market-specific behavior niche:
        actions = np.array(rollout.actions)
        longs = np.sum(actions == 1)
        shorts = np.sum(actions == 2)
        
        direction_bin = 0 # Neutral
        if longs > shorts * 1.5: direction_bin = 1 # Bullish
        elif shorts > longs * 1.5: direction_bin = 2 # Bearish
        
        activity_bin = min(3, int(4 * len(actions) / max_steps))
        success_flag = int(rollout.success)
        
        # Volatility niche handle from state
        last_state = rollout.states[-1] if rollout.states else 0
        vol_niche = (last_state // 3) % 2 
        
        return (direction_bin, activity_bin, success_flag, vol_niche)

    def _trim_cells(self) -> None:
        while len(self.cells) > self.max_cells:
            weakest_key = min(self.cells, key=lambda k: max(e.score for e in self.cells[k]))
            del self.cells[weakest_key]

    def __len__(self) -> int:
        return len(self.cells)

class MotifBank:
    """Legacy simple motif bank."""
    def __init__(self, max_items: int = 128):
        self.max_items = max_items
        self.items: list[tuple[tuple[int, ...], tuple[int, ...]]] = []

    def add_success(self, rollout: Rollout, window: int = 10) -> None:
        if not rollout.success or len(rollout.actions) < 2: return
        start = max(0, len(rollout.actions) - window)
        states = tuple(rollout.states[start : len(rollout.actions)])
        actions = tuple(rollout.actions[start : len(rollout.actions)])
        self.items.append((states, actions))
        if len(self.items) > self.max_items: self.items.pop(0)

    def reinforce(self, agent: QAgent, rng: np.random.Generator, passes: int = 3, reward: float = 0.1):
        if not self.items: return
        for _ in range(passes):
            states, actions = self.items[int(rng.integers(len(self.items)))]
            _reinforce_action_trace(agent, states, actions, reward)

    def __len__(self) -> int:
        return len(self.items)

@dataclass
class ScoredMotif:
    states: tuple[int, ...]
    actions: tuple[int, ...]
    score: float
    kind: str

class ScoredMotifBank:
    """Advanced Motif Bank with bootstrapping support."""
    def __init__(self, max_items: int = 160):
        self.max_items = max_items
        self.items: list[ScoredMotif] = []
        self.confirmed_count = 0
        self.candidate_count = 0

    def add_rollout(self, rollout: Rollout, max_steps: int, novelty: float = 0.0, window: int = 10) -> str | None:
        kind = _motif_kind(rollout, max_steps)
        if kind is None or len(rollout.actions) < 2: return None

        base_score = _motif_quality(rollout, max_steps, novelty, kind)
        # Extract multiple spans
        end_start = max(0, len(rollout.actions) - window)
        spans = [(end_start, len(rollout.actions))]
        
        for start, end in spans:
            states = tuple(rollout.states[start : end + 1])
            actions = tuple(rollout.actions[start:end])
            if actions:
                self.items.append(ScoredMotif(states, actions, base_score, kind))
        
        self.items.sort(key=lambda x: x.score, reverse=True)
        del self.items[self.max_items:]
        
        if kind.startswith("confirmed"): self.confirmed_count += 1
        else: self.candidate_count += 1
        return kind

    def reinforce(self, agent: QAgent, rng: np.random.Generator, passes: int = 3, reward: float = 0.08):
        if not self.items: return
        # Priority sampling based on score
        scores = np.array([max(0.01, item.score) for item in self.items])
        probs = scores / scores.sum()
        for _ in range(passes):
            item = self.items[int(rng.choice(len(self.items), p=probs))]
            # Boost confirmed ones, use lower reward for candidates
            kind_reward = reward if item.kind.startswith("confirmed") else reward * 0.45
            _reinforce_action_trace(agent, item.states, item.actions, kind_reward)

    def kind_count(self, prefix: str) -> int:
        return sum(1 for item in self.items if item.kind.startswith(prefix))

    def __len__(self) -> int:
        return len(self.items)

def _motif_kind(rollout: Rollout, max_steps: int) -> str | None:
    if rollout.success:
        if rollout.steps <= int(max_steps * 0.15): return "confirmed_fast"
        if rollout.steps <= int(max_steps * 0.30): return "confirmed_medium"
        return None
    # BOOTSTRAP: Candidate motifs based on equity progress
    # If final equity is above 1.02 but not a full 'success' (1.10)
    final_e = rollout.total_reward # total_reward stores cumulative equity in our Rollout
    if final_e > 0.02: return "candidate_progress"
    return None

def _motif_quality(rollout: Rollout, max_steps: int, novelty: float, kind: str) -> float:
    parent_success = 1.0 if rollout.success else 0.35
    parent_speed = 1.0 - min(rollout.steps, max_steps) / max_steps
    kind_bonus = 0.20 if kind == "confirmed_fast" else 0.08 if kind == "confirmed_medium" else 0.0
    return 0.35 * parent_success + 0.25 * parent_speed + 0.10 * novelty + kind_bonus

def _reinforce_action_trace(agent: QAgent, states: list[int] | tuple[int, ...], actions: list[int] | tuple[int, ...], reward: float):
    for i in range(len(actions)):
        s = states[i]
        a = actions[i]
        s_next = states[i+1]
        done = (i == len(actions) - 1)
        agent.update(s, a, reward, s_next, done)
