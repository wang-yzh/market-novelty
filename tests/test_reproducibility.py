from __future__ import annotations
# ruff: noqa: E402

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from agents import QAgent
from market.encoders_v3 import EldritchStateEncoder
from market.env_v3 import EldritchMarketEnv


def test_clone_copies_q_table_without_sharing_rng() -> None:
    rng = np.random.default_rng(7)
    agent = QAgent(4, 3, rng)
    agent.q[2, 1] = 1.5

    clone = agent.clone()

    assert clone is not agent
    assert clone.rng is not agent.rng
    np.testing.assert_array_equal(clone.q, agent.q)

    clone.q[2, 1] = -3.0
    assert agent.q[2, 1] == 1.5


def test_clone_with_seed_makes_tie_breaking_reproducible() -> None:
    agent = QAgent(2, 3, np.random.default_rng(11))

    first = agent.clone_with_seed(123)
    second = agent.clone_with_seed(123)

    assert [first.act(0, 0.0) for _ in range(8)] == [second.act(0, 0.0) for _ in range(8)]


def test_market_env_and_encoder_smoke() -> None:
    env = EldritchMarketEnv(window_size=10, max_steps=16, seed=7)
    obs = env.reset(seed=7)
    encoder = EldritchStateEncoder(window_size=6)

    state = encoder.encode(obs)

    assert 0 <= state < encoder.n_states

    next_obs, reward, done, info = env.step(0)

    assert next_obs.shape == obs.shape
    assert isinstance(reward, float)
    assert isinstance(done, bool)
    assert "equity" in info
