import sys
import os
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

# Add src to path
sys.path.append(str(Path(__file__).resolve().parents[1] / "src"))

from market.env_v3 import EldritchMarketEnv

def main():
    env = EldritchMarketEnv(seed=42)
    env.reset()
    
    prices = []
    regimes = []
    equities = []
    
    # Run one full episode with a random agent to see the market
    obs = env.reset(seed=np.random.randint(0, 1000))
    done = False
    while not done:
        # Just random actions
        action = np.random.randint(0, 3)
        obs, reward, done, info = env.step(action)
        prices.append(info["price"])
        regimes.append(info["regime"])
        equities.append(info["equity"])
        
    # Visualization
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
    
    # Price and Regime
    ax1.plot(prices, label="Price", color='blue', alpha=0.7)
    ax1.set_ylabel("Price")
    ax1.set_title("Eldritch Market v3: Price Path and Hidden Regimes")
    
    # Shade backgrounds based on regime
    regime_colors = {"BULL": "green", "BEAR": "red", "SHAKE": "orange", "STABLE": "gray"}
    unique_regimes = []
    last_r = None
    start_idx = 0
    for i, r in enumerate(regimes):
        if r != last_r:
            if last_r is not None:
                ax1.axvspan(start_idx, i, color=regime_colors[last_r], alpha=0.15)
            last_r = r
            start_idx = i
    ax1.axvspan(start_idx, len(regimes), color=regime_colors[last_r], alpha=0.15)
    
    # Legend for regimes
    from matplotlib.lines import Line2D
    custom_lines = [Line2D([0], [0], color=c, lw=4, alpha=0.3) for c in regime_colors.values()]
    ax1.legend(custom_lines, regime_colors.keys(), loc='upper left')

    # Equity (Random Agent)
    ax2.plot(equities, label="Equity (Random Agent)", color='black')
    ax2.axhline(1.0, color='red', linestyle='--')
    ax2.set_ylabel("Equity")
    ax2.set_xlabel("Steps")
    ax2.legend()
    
    output_path = Path(__file__).resolve().parents[1] / "outputs" / "market_v3_preview.png"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(output_path)
    print(f"Market preview saved to {output_path}")

if __name__ == "__main__":
    main()
