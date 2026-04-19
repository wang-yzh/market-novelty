from __future__ import annotations
import numpy as np

class SinisterMarketEnv:
    """
    A highly challenging market environment simulating real-world 'sinister' features:
    1. Regime Switching: Bull, Bear, and Crash modes.
    2. Volatility Clustering: High volatility stays high.
    3. Fat Tails: Extreme events are more frequent (using Student-t distribution).
    """
    def __init__(
        self,
        window_size: int = 5,
        max_steps: int = 150,
        base_fee: float = 0.001, # Higher fees (0.1%)
        seed: int | None = None
    ):
        self.window_size = window_size
        self.max_steps = max_steps
        self.base_fee = base_fee
        self.rng = np.random.default_rng(seed)
        
        self.prices = np.zeros(max_steps + window_size + 1)
        self.steps = 0
        self.position = 0 
        self.equity = 1.0
        self.current_vol = 0.002
        self.regime = "neutral" # neutral, bull, bear, crash

    def reset(self, seed: int | None = None) -> np.ndarray:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
            
        self.prices[0] = 100.0
        self.current_vol = 0.002
        self.regime = "neutral"
        
        for i in range(1, len(self.prices)):
            # 1. Regime Switching Logic
            prob = self.rng.random()
            if prob < 0.02: # 2% chance to switch regime every step
                self.regime = self.rng.choice(["neutral", "bull", "bear", "crash"], p=[0.5, 0.2, 0.2, 0.1])
            
            # 2. Set drift and target vol based on regime
            drift = 0.0
            target_vol = 0.002
            
            if self.regime == "bull":
                drift = 0.0005
                target_vol = 0.0015
            elif self.regime == "bear":
                drift = -0.0005
                target_vol = 0.003
            elif self.regime == "crash":
                drift = -0.005 # Heavy sell-off
                target_vol = 0.015 # High chaos
            
            # 3. Volatility Clustering (Simple AR(1) process for vol)
            self.current_vol = 0.8 * self.current_vol + 0.2 * target_vol
            
            # 4. Fat Tails: Using Student-t with 3 degrees of freedom for shocks
            # Scaling: std of t-distribution with df=3 is sqrt(3/(3-2)) = sqrt(3)
            shock = self.rng.standard_t(df=3) * (self.current_vol / np.sqrt(3))
            
            change = drift + shock
            self.prices[i] = self.prices[i-1] * np.exp(change)
            
        self.steps = 0
        self.position = 0
        self.equity = 1.0
        return self._get_obs()
        
    def _get_obs(self) -> np.ndarray:
        start = self.steps
        end = self.steps + self.window_size
        window_prices = self.prices[start:end+1]
        returns = np.diff(window_prices) / window_prices[:-1]
        # Normalize returns for encoder to better handle high vol
        returns = np.clip(returns / 0.005, -2.0, 2.0)
        return np.append(returns, float(self.position))

    def step(self, action: int) -> tuple[np.ndarray, float, bool, dict]:
        prev_price = self.prices[self.steps + self.window_size]
        self.steps += 1
        curr_price = self.prices[self.steps + self.window_size]
        
        mkt_return = (curr_price - prev_price) / prev_price
        
        # Slippage simulation: higher costs in high volatility
        actual_fee = self.base_fee * (1.0 + 100.0 * self.current_vol) 
        
        reward = 0.0
        if action != self.position:
            reward -= actual_fee # Double penalty for flipping position
            
        if action == 1: # Long
            reward += mkt_return
        elif action == 2: # Short
            reward -= mkt_return
            
        self.position = action
        self.equity *= (1.0 + reward)
        
        # Dead-simple success: stay alive and beat inflation
        done = (self.steps >= self.max_steps) or (self.equity < 0.3)
        info = {
            "price": curr_price,
            "equity": self.equity,
            "success": self.equity > 1.02, 
            "position": self.position,
            "regime": self.regime
        }
        
        return self._get_obs(), reward, done, info

    @property
    def n_actions(self) -> int:
        return 3
