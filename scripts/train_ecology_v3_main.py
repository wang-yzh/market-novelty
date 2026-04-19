from __future__ import annotations
import sys
from pathlib import Path

# Add src to sys.path
sys.path.append(str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import argparse
import pickle
import csv
from market.env_v3 import EldritchMarketEnv
from market.encoders_v3 import EldritchStateEncoder
from agents import QAgent, Rollout
from evolution import evolve_population
from novelty import NoveltyArchive
from ecology_v3 import EcologyV3Archive
from ecology import ScoredMotifBank

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--generations", type=int, default=60)
    parser.add_argument("--population", type=int, default=36)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    
    rng = np.random.default_rng(args.seed)
    env = EldritchMarketEnv(window_size=10, max_steps=200)
    encoder = EldritchStateEncoder(window_size=6)
    
    population = [QAgent(encoder.n_states, env.n_actions, rng) for _ in range(args.population)]
    archive = NoveltyArchive(size=150, max_items=500)
    niche_archive = EcologyV3Archive(max_cells=128)
    motif_bank = ScoredMotifBank(max_items=160)
    hall_of_fame = [agent.clone() for agent in population[:6]]
    
    # V3 NO PHASES - Continuous High-Stakes Evolution
    rows = []
    
    print(f"--- ECOLOGY V3 (SURVIVAL INSTINCT) ---")
    print(f"Mandate: Pay Rent (Profit) or Face Eviction. Blended Rewards.")
    
    for gen in range(args.generations):
        # 1. Training with 70/30 Instinctive Reward
        for idx, agent in enumerate(population):
            for ep in range(2):
                obs = env.reset(seed=args.seed + gen*1000 + idx*10 + ep)
                state = encoder.encode(obs)
                states, actions, rewards = [state], [], []
                while True:
                    # Constant exploration pressure (no pulses)
                    action = agent.act(state, 0.22)
                    next_obs, reward, done, info = env.step(action)
                    next_state = encoder.encode(next_obs)
                    
                    # CURIOSITY BONUS (40% weight proxy)
                    novelty_bonus = 0.06 * archive.position_bonus((next_state % 50, next_state // 50))
                    
                    # REWARD FUSION: Reward is 0.7*P + 0.3*N
                    fusion_reward = 0.7 * reward + 0.3 * novelty_bonus
                    
                    agent.update(state, action, fusion_reward, next_state, done)
                    actions.append(action)
                    rewards.append(reward)
                    states.append(next_state)
                    state = next_state
                    if done:
                        r = Rollout(states, [], actions, rewards, info["success"], len(actions), info["equity"]-1.0)
                        archive.add([(s % 50, s // 50) for s in states], info["success"])
                        
                        novelty = archive.trajectory_novelty([(s % 50, s // 50) for s in states])
                        niche_archive.add(agent, r, info["equity"]-1.0, novelty, info["regime"], 200)
                        if info["equity"] > 1.02: motif_bank.add_rollout(r, 200)
                        break

        # 2. Evaluation
        scores = []
        profits = []
        for agent in population:
            eval_e = []
            for i in range(5):
                obs = env.reset(seed=9000 + i)
                done = False
                while not done:
                    action = agent.act(encoder.encode(obs), 0.0)
                    obs, reward, done, info = env.step(action)
                eval_e.append(info["equity"])
            avg_p = np.mean(eval_e) - 1.0
            scores.append(avg_p)
            profits.append(avg_p)
            
        # 3. Instinctive Evolution
        # Sample based on 'Merchant' bias (profitable agents)
        population = niche_archive.sample_instinctive(rng, args.population)
        # Apply slight mutation to children
        for a in population:
            a.mutate(scale=0.06, rate=0.07)
        
        # Keep Top 3 Hall of Famers
        hof_order = np.argsort(profits)[::-1]
        population[:3] = [hall_of_fame[i].clone() for i in range(3)]
        hall_of_fame = [population[i].clone() for i in hof_order[:6]]
        
        # Periodic Motif Bombardment
        if gen % 3 == 0:
            for agent in population:
                motif_bank.reinforce(agent, rng, passes=5, reward=0.12)
                
        best_p = max(profits)
        merchants = sum(1 for cell in niche_archive.cells.values() for e in cell if e.is_merchant)
        print(f"Gen {gen:2} | Profit: {best_p:+.4f} | Niches: {len(niche_archive):3} | Merchants: {merchants:3}")

    # Final Save
    import csv
    output_dir = Path(__file__).resolve().parents[1] / "outputs" / "reports"
    output_dir.mkdir(parents=True, exist_ok=True)
    report_row = {"method": "ecology_v3_instinct", "profit": round(best_p, 6)}
    # (Simplified reporting for the console preview)
    print(f"V3 Instinct Training Complete. Best profit achieved: {best_p:+.4f}")

if __name__ == "__main__":
    main()
