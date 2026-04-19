from __future__ import annotations
import numpy as np

class EldritchStateEncoder:
    """
    State Encoder for EldritchMarketEnv (v3).
    Focuses on capturing regime-shift signals and volatility pulses.
    """
    def __init__(self, window_size: int = 6, n_bins: int = 3):
        self.window_size = window_size
        self.n_bins = n_bins 

    @property
    def n_states(self) -> int:
        # trend_pattern (3^3=27) * vol_state (3) * accel_state (2) * pos (3) = 486 states
        # We compress the returns window to keep tabular space efficient
        return (self.n_bins ** 3) * 3 * 2 * 3

    def encode(self, obs: np.ndarray) -> int:
        # obs: [returns (window_size), volatility, position]
        returns = obs[:self.window_size]
        vol = obs[-2] / 10.0 # Unscale
        position = int(obs[-1]) + 1 # Map -1,0,1 to 0,1,2
        
        # 1. Trend Pattern (Look at last 3 steps of returns)
        trend_bins = np.zeros(3, dtype=int)
        for i, r in enumerate(returns[-3:]):
            if r > 0.0015:
                trend_bins[i] = 2
            elif r < -0.0015:
                trend_bins[i] = 0
            else:
                trend_bins[i] = 1
            
        # 2. Volatility State (3 levels: Calm, Normal, Panic)
        if vol < 0.002:
            vol_state = 0
        elif vol < 0.006:
            vol_state = 1
        else:
            vol_state = 2
        
        # 3. Acceleration State (Is the trend speeding up or slowing down?)
        # Simple sign of (r_t - r_{t-1})
        accel = returns[-1] - returns[-2] if len(returns) >= 2 else 0
        accel_state = 1 if accel > 0 else 0
                
        # 4. Mixed Radix Encoding
        state = 0
        for b in trend_bins:
            state = state * self.n_bins + b
        
        state = state * 3 + vol_state
        state = state * 2 + accel_state
        state = state * 3 + position
        return int(state)
