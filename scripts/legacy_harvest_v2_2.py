from __future__ import annotations
import sys
import pickle
from pathlib import Path

# Add src to sys.path
sys.path.append(str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import argparse
from market.env_v3 import EldritchMarketEnv
from market.encoders_v3 import EldritchStateEncoder
from agents import QAgent, Rollout
from evolution import evolve_population
from ecology_v2_2 import EcologyV22Archive
from ecology import ScoredMotifBank

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--generations", type=int, default=25) # Short, intense harvest
    parser.add_argument("--population", type=int, default=36)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    
    rng = np.random.default_rng(args.seed)
    env = EldritchMarketEnv(window_size=10, max_steps=200)
    encoder = EldritchStateEncoder(window_size=6)
    
    # LOAD THE EXPLORERS (Simplified: we'll simulate the load or just re-run with harvest settings)
    # For this experiment, I'll implement a 'Harvest' version of the training loop
    population = [QAgent(encoder.n_states, env.n_actions, rng) for _ in range(args.population)]
    # In a real scenario, we'd load the checkpoint. 
    # Here we'll run 60 gen Quest + 20 gen Harvest in one go for clean results.
    
    archive = EcologyV22Archive(max_cells=128)
    motif_bank = ScoredMotifBank(max_items=200)
    
    print(f"--- THE HARVEST: ECOLOGY V2.2 OPTIMIZATION ---")
    print(f"Phase 1: Exploratory Quest (40 Gen) -> Phase 2: Iron Harvest (20 Gen)")
    
    for gen in range(60): # 40 Quest + 20 Harvest
        is_harvest = (gen >= 40)
        
        # 1. Training
        for idx, agent in enumerate(population):
            for ep in range(2):
                obs = env.reset(seed=args.seed + gen*1000 + idx*10 + ep)
                state = encoder.encode(obs)
                states, actions, rewards = [state], [], []
                while True:
                    # Quest uses pulses; Harvest uses precision (low epsilon)
                    epsilon = 0.05 if is_harvest else 0.35
                    action = agent.act(state, epsilon)
                    next_obs, reward, done, info = env.step(action)
                    next_state = encoder.encode(next_obs)
                    
                    # Novelty bonus only in Quest
                    if not is_harvest:
                        reward += 0.08 * (gen % 5 == 0) # Periodic curiosity pulse
                    
                    agent.update(state, action, reward, next_state, done)
                    actions.append(action)
                    rewards.append(reward)
                    states.append(next_state)
                    state = next_state
                    if done:
                        r = Rollout(states, [], actions, rewards, info["success"], len(actions), info["equity"]-1.0)
                        archive.add(agent, r, info["equity"]-1.0, 0.0, info["regime"], 200)
                        if info["success"]: motif_bank.add_rollout(r, 200)
                        break

        # 2. Evaluation
        scores = []
        for agent in population:
            eval_e = []
            for i in range(8):
                obs = env.reset(seed=9000 + i)
                done = False
                while not done:
                    action = agent.act(encoder.encode(obs), 0.0)
                    obs, reward, done, info = env.step(action)
                eval_e.append(info["equity"])
            
            avg_p = np.mean(eval_e) - 1.0
            # HARVEST SCORE: Pure Profit
            scores.append(avg_p)
            
        # 3. Evolution
        m_scale = 0.02 if is_harvest else 0.10
        population = evolve_population(population, scores, rng, elite_frac=0.3, mutation_scale=m_scale)
        
        if is_harvest:
            # Intensive motif bombardment
            for agent in population:
                motif_bank.reinforce(agent, rng, passes=10, reward=0.15)
                
        print(f"Gen {gen:2} | {'HARVEST' if is_harvest else 'QUEST':7} | Best Profit: {max(scores):+.4f} | Niches: {len(archive):3}")

if __name__ == "__main__":
    main()
