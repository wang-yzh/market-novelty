from __future__ import annotations
import numpy as np
from dataclasses import dataclass

@dataclass
class MarketRegime:
    name: str
    hurst: float      # > 0.5 momentum, < 0.5 mean-reversion
    base_vol: float   # Target volatility level
    drift: float      # Long-term trend
    persistence: float # How long this regime tends to last (0-1)

class EldritchMarketEnv:
    """
    Refined Market Environment (v3).
    Focuses on 'Structured Complexity' rather than extreme toxicity.
    """
    def __init__(
        self,
        window_size: int = 10,
        max_steps: int = 250, # Longer episodes for better learning
        base_fee: float = 0.0005,
        seed: int | None = None
    ):
        self.window_size = window_size
        self.max_steps = max_steps
        self.base_fee = base_fee
        self.rng = np.random.default_rng(seed)
        
        # Define 4 distinct but reasonable regimes
        self.regimes = {
            "BULL": MarketRegime("BULL", 0.65, 0.0015, 0.0003, 0.98),
            "BEAR": MarketRegime("BEAR", 0.60, 0.0025, -0.0004, 0.97),
            "SHAKE": MarketRegime("SHAKE", 0.35, 0.0035, 0.0, 0.95),  # Mean reverting / Trap
            "STABLE": MarketRegime("STABLE", 0.50, 0.0010, 0.0, 0.99) # Low vol / Range
        }
        
        self.prices = np.zeros(max_steps + window_size + 1)
        self.steps = 0
        self.position = 0 # -1, 0, 1
        self.equity = 1.0
        self.current_regime_name = "STABLE"
        self.vol_history = []

    def reset(self, seed: int | None = None) -> np.ndarray:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
            
        self.prices[0] = 100.0
        self.equity = 1.0
        self.steps = 0
        self.position = 0
        self.current_regime_name = "STABLE"
        self.vol_history = [0.0015] * 5
        
        self._generate_path()
        return self._get_obs()

    def _generate_path(self):
        """
        Generates a complex but structured price path.
        """
        curr_price = 100.0
        regime = self.regimes[self.current_regime_name]
        curr_vol = regime.base_vol
        
        for i in range(1, len(self.prices)):
            # 1. Smooth Regime Transition
            if self.rng.random() > regime.persistence:
                self.current_regime_name = self.rng.choice(list(self.regimes.keys()))
                regime = self.regimes[self.current_regime_name]
            
            # 2. GARCH-like Volatility Clustering
            # Today's vol depends on yesterday's and target vol
            if i > 1:
                prev_ret = abs(np.log(self.prices[i-1] / self.prices[i-2])) if self.prices[i-2] > 0 else 0
                curr_vol = 0.1 * regime.base_vol + 0.8 * curr_vol + 0.1 * prev_ret
            
            # 3. Fractal Momentum (Hurst-driven)
            momentum = 0.0
            if i > 5:
                # Calculate simple autocorrelation-based momentum
                lookback = 5
                ret_vector = np.diff(self.prices[i-lookback-1:i]) / self.prices[i-lookback-1:i-1]
                # If hurst > 0.5, follow the recent mean direction
                momentum = np.mean(ret_vector) * (regime.hurst - 0.5) * 2.5
            
            # 4. Generate return with Merton-lite jumps
            jump = 0.0
            if self.rng.random() < 0.01: # 1% reasonable jump prob
                jump = self.rng.normal(0, curr_vol * 5)
                
            ret = self.rng.normal(regime.drift + momentum, curr_vol) + jump
            curr_price *= np.exp(ret)
            self.prices[i] = curr_price

    def _get_obs(self) -> np.ndarray:
        idx = self.steps + self.window_size
        window_prices = self.prices[self.steps:idx+1]
        returns = np.diff(window_prices) / window_prices[:-1]
        
        # Rational indicators: RSI-lite and Volatility
        # RSI-lite: fraction of up-moves in the window
        ups = returns[returns > 0].sum() if any(returns > 0) else 0
        downs = abs(returns[returns < 0].sum()) if any(returns < 0) else 1e-9
        rsi = ups / (ups + downs)
        
        vol = np.std(returns)
        
        # Feature vector
        return np.concatenate([
            returns, 
            [rsi], 
            [vol * 100.0], 
            [float(self.position)]
        ])

    def step(self, action: int) -> tuple[np.ndarray, float, bool, dict]:
        # Action map: 0:HOLD, 1:LONG, 2:SHORT
        target_pos = 0
        if action == 1:
            target_pos = 1
        elif action == 2:
            target_pos = -1
        
        prev_price = self.prices[self.steps + self.window_size]
        self.steps += 1
        curr_price = self.prices[self.steps + self.window_size]
        
        mkt_ret = (curr_price - prev_price) / prev_price
        
        # Reasonable Slippage: scales with volatility
        vol_now = np.std(np.diff(self.prices[max(0, self.steps+self.window_size-10):self.steps+self.window_size+1]))
        slippage = vol_now * 0.1
        
        fee = 0.0
        if target_pos != self.position:
            fee = self.base_fee + slippage
            
        reward = (mkt_ret * target_pos) - fee
        self.position = target_pos
        self.equity *= (1.0 + reward)
        
        done = bool((self.steps >= self.max_steps) or (self.equity < 0.5))
        
        info = {
            "regime": self.current_regime_name,
            "equity": self.equity,
            "success": self.equity > 1.05,
            "price": curr_price
        }
        return self._get_obs(), reward, done, info

    @property
    def n_actions(self) -> int:
        return 3
