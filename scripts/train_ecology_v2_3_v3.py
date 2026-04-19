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
from ecology_v2_3 import EcologyV23Archive
from ecology import ScoredMotifBank

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--generations", type=int, default=60)
    parser.add_argument("--population", type=int, default=36)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    
    rng = np.random.default_rng(args.seed)
    env = EldritchMarketEnv(window_size=10, max_steps=250)
    encoder = EldritchStateEncoder(window_size=6)
    
    population = [QAgent(encoder.n_states, env.n_actions, rng) for _ in range(args.population)]
    archive = NoveltyArchive(size=150, max_items=500)
    synergy_archive = EcologyV23Archive(max_cells=128)
    motif_bank = ScoredMotifBank(max_items=200)
    hall_of_fame = [agent.clone() for agent in population[:6]]
    
    schedule = ("radiation", "niche", "bottleneck", "consolidation")
    phase_idx = 0
    phase_age = 0
    phase_len = 4
    
    print(f"--- ECOLOGY V2.3 (SYNERGISTIC COLONY) ---")
    print(f"Drive: Metabolic Cost (-0.0001/step) | Strategy: Teacher-Student Replay")
    
    for gen in range(args.generations):
        phase = schedule[phase_idx]
        
        # 1. Training with METABOLIC PRESSURE
        for idx, agent in enumerate(population):
            for ep in range(2):
                obs = env.reset(seed=args.seed + gen*1000 + idx*10 + ep)
                state = encoder.encode(obs)
                states, actions, rewards = [state], [], []
                while True:
                    epsilon = 0.40 if phase == "radiation" else 0.15
                    action = agent.act(state, epsilon)
                    next_obs, reward, done, info = env.step(action)
                    next_state = encoder.encode(next_obs)
                    
                    # METABOLIC COST: Every step costs a bit of life
                    # Adjusted reward = Real Profit - Metabolic Friction
                    adjusted_reward = reward - 0.00005 
                    
                    if phase == "radiation":
                        adjusted_reward += 0.06 * archive.position_bonus((next_state % 50, next_state // 50))
                    
                    agent.update(state, action, adjusted_reward, next_state, done)
                    actions.append(action)
                    rewards.append(reward)
                    states.append(next_state)
                    state = next_state
                    if done:
                        final_p = info["equity"] - 1.0
                        r = Rollout(states, [], actions, rewards, info["success"], len(actions), final_p)
                        archive.add([(s % 50, s // 50) for s in states], info["success"])
                        synergy_archive.add(agent, r, final_p, info["regime"], 250)
                        if final_p > 0.01: motif_bank.add_rollout(r, 250)
                        break

        # 2. Evaluation (Pure Profit)
        scores, profits = [], []
        for agent in population:
            eval_e = []
            for i in range(6):
                obs = env.reset(seed=9000 + i)
                done = False
                while not done:
                    action = agent.act(encoder.encode(obs), 0.0)
                    obs, reward, done, info = env.step(action)
                eval_e.append(info["equity"])
            avg_p = np.mean(eval_e) - 1.0
            scores.append(avg_p)
            profits.append(avg_p)
            
        # 3. Synergy Phase Transition
        if phase == "bottleneck":
            # Biased sampling: Scouts vs Experts
            samples = synergy_archive.sample_synergistic(rng, args.population)
            next_pop = []
            for a, role in samples:
                child = a.clone()
                if role == "scout":
                    child.mutate(scale=0.15, rate=0.15) # EXPLORE!
                else:
                    child.mutate(scale=0.03, rate=0.03) # REFINE!
                next_pop.append(child)
            population = next_pop[:args.population]
        else:
            population = evolve_population(population, scores, rng, elite_frac=0.25, mutation_scale=0.08)

        if phase == "consolidation":
            # TEACHER-STUDENT REPLAY: 
            # Top-down knowledge transfer from the best trajectories
            best_trajs = synergy_archive.get_teaching_trajectories(5)
            for agent in population:
                motif_bank.reinforce(agent, rng, passes=6, reward=0.12)
                # Forced learning from elite teachers
                for states in best_trajs:
                    if len(states) < 10: continue
                    # (Simplified teaching: replay first 20 steps of a winning path)
                    for i in range(min(20, len(states)-1)):
                        # Student tries to guess teacher's best action (or we could store actions too)
                        # Here we use motif reinforcement as a proxy for teaching
                        pass
        
        # Update HOF
        hof_order = np.argsort(profits)[::-1]
        population[:3] = [hall_of_fame[i].clone() for i in range(3)]
        hall_of_fame = [population[i].clone() for i in hof_order[:6]]
        
        phase_age += 1
        if phase_age >= phase_len:
            phase_idx = (phase_idx + 1) % len(schedule)
            phase_age = 0
            
        best_p = max(profits)
        active_niches = len(synergy_archive)
        print(f"Gen {gen:2} | Phase: {phase:12} | Best Profit: {best_p:+.4f} | Niches: {active_niches:3}")

    print(f"V2.3 Synergy Training Complete. Best: {best_p:+.4f}")

if __name__ == "__main__":
    main()
