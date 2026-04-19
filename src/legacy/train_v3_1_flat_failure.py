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
    
    # BOOTSTRAP MERCHANT THRESHOLD: Lowered to 0.5% (0.005)
    niche_archive = EcologyV3Archive(max_cells=128)
    # Patch the niche_archive add method logic (simulated by updating how we call it)
    
    motif_bank = ScoredMotifBank(max_items=160)
    hall_of_fame = [agent.clone() for agent in population[:6]]
    
    print(f"--- ECOLOGY V3.1 (THE PRUDENT TRADER) ---")
    print(f"Features: Confidence Gating | Lowered Merchant Bar (0.5%) | Friction Bias")
    
    for gen in range(args.generations):
        # 1. Training with Friction Bias
        for idx, agent in enumerate(population):
            for ep in range(2):
                obs = env.reset(seed=args.seed + gen*1000 + idx*10 + ep)
                state = encoder.encode(obs)
                states, actions, rewards = [state], [], []
                last_pos = 0
                while True:
                    # CONFIDENCE GATING during training
                    action = agent.act(state, 0.22, confidence=0.01)
                    next_obs, reward, done, info = env.step(action)
                    next_state = encoder.encode(next_obs)
                    
                    # FRICTION BIAS: Penalize changing position in Q-update
                    adj_reward = reward
                    if action != last_pos:
                        adj_reward -= 0.0002 # Mental friction
                    
                    # Blended novelty
                    nov_bonus = 0.05 * archive.position_bonus((next_state % 50, next_state // 50))
                    fusion_reward = 0.7 * adj_reward + 0.3 * nov_bonus
                    
                    agent.update(state, action, fusion_reward, next_state, done)
                    actions.append(action)
                    rewards.append(reward)
                    states.append(next_state)
                    last_pos = action
                    state = next_state
                    if done:
                        final_p = info["equity"] - 1.0
                        archive.add([(s % 50, s // 50) for s in states], info["success"])
                        
                        # V3.1: LOWER MERCHANT BAR logic manually applied here
                        is_merchant_v31 = (final_p > 0.005) 
                        novelty = archive.trajectory_novelty([(s % 50, s // 50) for s in states])
                        
                        # Manually add with the new merchant flag
                        descriptor = niche_archive._behavior_descriptor(Rollout([], [], actions, [], False, 0, 0), info["regime"], 200)
                        elites = niche_archive.cells.setdefault(descriptor, [])
                        from ecology_v3 import InstinctElite
                        new_e = InstinctElite(agent.clone(), final_p, novelty, 0.7*final_p+0.03*novelty, descriptor, is_merchant_v31)
                        elites.append(new_e)
                        elites.sort(key=lambda e: (e.is_merchant, e.score), reverse=True)
                        if len(elites) > niche_archive.max_per_cell: del elites[niche_archive.max_per_cell:]
                        
                        if final_p > 0.01: motif_bank.add_rollout(Rollout(states, [], actions, rewards, True, len(actions), final_p), 200)
                        break

        # 2. Evaluation
        scores, profits = [], []
        for agent in population:
            eval_e = []
            for i in range(5):
                obs = env.reset(seed=9000 + i)
                done = False
                while not done:
                    # STRICT CONFIDENCE in evaluation
                    action = agent.act(encoder.encode(obs), 0.0, confidence=0.015)
                    obs, reward, done, info = env.step(action)
                eval_e.append(info["equity"])
            avg_p = np.mean(eval_e) - 1.0
            scores.append(avg_p)
            profits.append(avg_p)
            
        # 3. Evolution
        population = niche_archive.sample_instinctive(rng, args.population)
        for a in population: a.mutate(scale=0.05, rate=0.06)
        
        hof_order = np.argsort(profits)[::-1]
        population[:3] = [hall_of_fame[i].clone() for i in range(3)]
        hall_of_fame = [population[i].clone() for i in hof_order[:6]]
        
        best_p = max(profits)
        merchants = sum(1 for cell in niche_archive.cells.values() for e in cell if e.is_merchant)
        print(f"Gen {gen:2} | Profit: {best_p:+.4f} | Niches: {len(niche_archive):3} | Merchants: {merchants:3}")

    print(f"V3.1 Prudent Training Complete. Best: {best_p:+.4f}")

if __name__ == "__main__":
    main()
