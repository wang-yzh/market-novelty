from __future__ import annotations
import numpy as np

class MarketStateEncoder:
    """
    Advanced Encoder for Sinister Markets.
    Captures: 1. Returns trend (3 bins), 2. Volatility (2 bins), 3. Position (3 bins).
    """
    def __init__(self, window_size: int = 4, n_bins: int = 3):
        self.window_size = window_size
        self.n_bins = n_bins 

    @property
    def n_states(self) -> int:
        # returns_pattern (3^4=81) * vol_flag (2) * position (3) = 486 states
        return (self.n_bins ** self.window_size) * 2 * 3

    def encode(self, obs: np.ndarray) -> int:
        returns = obs[:-1]
        position = int(obs[-1])
        
        # 1. Quantize returns (Trend)
        bins = np.zeros(self.window_size, dtype=int)
        for i, r in enumerate(returns[:self.window_size]):
            # Use wider thresholds for sinister market
            if r > 0.001:
                bins[i] = 2
            elif r < -0.001:
                bins[i] = 0
            else:
                bins[i] = 1
                
        # 2. Volatility bit (Is the market going crazy?)
        # Standard deviation of the last few returns
        vol = np.std(returns)
        vol_bit = 1 if vol > 0.004 else 0 # High volatility threshold
                
        # 3. Mixed radix encoding
        state = 0
        for b in bins:
            state = state * self.n_bins + b
        
        state = state * 2 + vol_bit
        state = state * 3 + position
        return int(state)
