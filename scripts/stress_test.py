from __future__ import annotations
import sys
import pickle
from pathlib import Path
import numpy as np
import argparse

# Add src to sys.path
sys.path.append(str(Path(__file__).resolve().parents[1] / "src"))

from market.env import SinisterMarketEnv
from market.encoders import MarketStateEncoder

class HyperSinisterMarket(SinisterMarketEnv):
    """
    Even more sinister than the sinister market.
    """
    def __init__(self, **kwargs):
        # Double the base fee and double the crash probability
        super().__init__(base_fee=0.002, **kwargs)
        
    def reset(self, seed: int | None = None) -> np.ndarray:
        obs = super().reset(seed)
        # Manually inject more chaos into the prices we just generated
        for i in range(1, len(self.prices)):
            if self.rng.random() < 0.05: # 5% chance of a localized shock per step
                shock = self.rng.normal(0, 0.02) # 2% sudden jump/drop
                self.prices[i:] *= (1.0 + shock)
        return obs

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, default="outputs/checkpoints/best_agent.pkl")
    parser.add_argument("--trials", type=int, default=100)
    args = parser.parse_args()
    
    checkpoint_path = Path(__file__).resolve().parents[1] / args.checkpoint
    if not checkpoint_path.exists():
        print(f"Error: Checkpoint not found at {checkpoint_path}. Please run training first.")
        return

    with open(checkpoint_path, "rb") as f:
        agent = pickle.load(f)
        
    env = HyperSinisterMarket(window_size=5, max_steps=150)
    encoder = MarketStateEncoder(window_size=4)
    
    print(f"--- HYPER STRESS TEST ---")
    print(f"Testing Agent on {args.trials} seeds...")
    print(f"Conditions: 0.2% Fee | 5% Shock Prob | Hyper Volatility")
    
    results = []
    survived = 0
    profits = []
    
    for i in range(args.trials):
        obs = env.reset(seed=20000 + i)
        done = False
        step_returns = []
        last_equity = 1.0
        
        while not done:
            state = encoder.encode(obs)
            action = agent.act(state, 0.0) # Greedy only
            obs, reward, done, info = env.step(action)
            
            # Tracking returns for Sharpe
            curr_equity = info["equity"]
            step_return = (curr_equity - last_equity) / last_equity
            step_returns.append(step_return)
            last_equity = curr_equity
            
        final_equity = info["equity"]
        profits.append(final_equity - 1.0)
        
        if final_equity > 0.4:
            survived += 1
            
        sharpe = np.mean(step_returns) / np.std(step_returns) if np.std(step_returns) > 0 else 0
        results.append({
            "profit": final_equity - 1.0,
            "sharpe": sharpe,
            "survived": final_equity > 0.4
        })

    avg_profit = np.mean(profits)
    std_profit = np.std(profits)
    survival_rate = survived / args.trials
    avg_sharpe = np.mean([r["sharpe"] for r in results])

    print(f"\nFinal Statistics over {args.trials} trials:")
    print(f"Survival Rate: {survival_rate:.1%}")
    print(f"Average Profit: {avg_profit:+.4f} (std: {std_profit:.4f})")
    print(f"Average Sharpe: {avg_sharpe:.4f}")
    
    if avg_profit > 0 and survival_rate > 0.9:
        print("\nCONCLUSION: AGENT IS HIGHLY ROBUST!")
    elif survival_rate > 0.8:
        print("\nCONCLUSION: AGENT IS MODERATELY ROBUST BUT VULNERABLE TO EXTREMES.")
    else:
        print("\nCONCLUSION: AGENT FAILED THE HYPER STRESS TEST.")

if __name__ == "__main__":
    main()
