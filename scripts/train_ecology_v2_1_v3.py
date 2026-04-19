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
from evolution import evolve_population, EvalResult, crossover
from novelty import NoveltyArchive
from replay import SuccessReplayBank
from ecology_v2 import EcologyV2Archive
from ecology import ScoredMotifBank

def calculate_sortino(equities: list[float]) -> float:
    rets = np.diff(equities) / equities[:-1]
    downside_rets = rets[rets < 0]
    # Stability protection
    if len(downside_rets) == 0: return np.mean(rets) / 1e-7
    std = np.std(downside_rets)
    return np.mean(rets) / (std + 1e-9)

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
    archive = NoveltyArchive(size=150, max_items=400)
    niche_archive = EcologyV2Archive(max_cells=128)
    motif_bank = ScoredMotifBank(max_items=200)
    hall_of_fame = [agent.clone() for agent in population[:6]]
    
    schedule = ("radiation", "niche", "stress", "bottleneck", "alpha_consolidation")
    phase_idx = 0
    phase_age = 0
    phase_len = 4
    rows = []
    
    print(f"--- CYCLIC ECOLOGY V2.1 (ADAPTIVE ALPHA) ---")
    print(f"Enhancements: Dynamic Mutation | Safe Sortino | Multi-Expert Motifs")
    
    for gen in range(args.generations):
        phase = schedule[phase_idx]
        
        # 1. Active Training
        for idx, agent in enumerate(population):
            for ep in range(2):
                obs = env.reset(seed=args.seed + gen*1000 + idx*10 + ep)
                state = encoder.encode(obs)
                states, actions, rewards = [state], [], []
                while True:
                    action = agent.act(state, 0.40 if phase == "radiation" else 0.12)
                    next_obs, reward, done, info = env.step(action)
                    next_state = encoder.encode(next_obs)
                    
                    if phase == "radiation":
                        reward += 0.05 * archive.position_bonus((next_state % 50, next_state // 50))
                    
                    agent.update(state, action, reward, next_state, done)
                    actions.append(action)
                    rewards.append(reward)
                    states.append(next_state)
                    state = next_state
                    if done:
                        r = Rollout(states, [], actions, rewards, info["success"], len(actions), info["equity"]-1.0)
                        archive.add([(s % 50, s // 50) for s in states], info["success"])
                        motif_bank.add_rollout(r, 200)
                        niche_archive.add(agent, r, info["equity"]-1.0, info["regime"], 200)
                        break

        # 2. Evaluation
        scores, profits, sharpes = [], [], []
        results_raw = []
        for agent in population:
            eval_e, eval_sortinos = [], []
            for i in range(8):
                obs = env.reset(seed=9000 + i)
                done = False
                eqs = [1.0]
                while not done:
                    action = agent.act(encoder.encode(obs), 0.0)
                    obs, reward, done, info = env.step(action)
                    eqs.append(info["equity"])
                eval_e.append(info["equity"])
                eval_sortinos.append(calculate_sortino(eqs))
            
            avg_p = np.mean(eval_e) - 1.0
            avg_s = np.mean(eval_sortinos)
            scores.append(avg_p + 0.15 * avg_s)
            profits.append(avg_p)
            sharpes.append(avg_s)
            
        # 3. Evolutionary Transition
        if phase == "bottleneck":
            # Preserve multi-weather experts
            next_pop = []
            for regime in ["BULL", "BEAR", "SHAKE", "STABLE"]:
                next_pop.extend(niche_archive.best_by_regime(regime, 3))
            
            # Smart sampling with activity-weighted mutation
            samples = niche_archive.sample_with_activity(rng, args.population - len(next_pop))
            for a, act in samples:
                child = a.clone()
                child.mutate(scale=0.08 * act, rate=0.08 * act)
                next_pop.append(child)
            population = next_pop[:args.population]
        else:
            # Normal evolution but with activity awareness for HoF re-entry
            population = evolve_population(population, scores, rng, elite_frac=0.25, mutation_scale=0.07)

        if phase == "alpha_consolidation":
            # Multi-motif bombardment
            for agent in population:
                motif_bank.reinforce(agent, rng, passes=8, reward=0.11)
        
        # Update HOF
        hof_order = np.argsort(sharpes)[::-1]
        hall_of_fame = [population[i].clone() for i in hof_order[:6]]
        
        phase_age += 1
        if phase_age >= phase_len:
            phase_idx = (phase_idx + 1) % len(schedule)
            phase_age = 0
            
        best_idx = np.argmax(scores)
        report_row = {
            "method": "cyclic_ecology_v2_1",
            "seed": args.seed,
            "generation": gen,
            "profit": round(profits[best_idx], 6),
            "sharpe_like": round(sharpes[best_idx], 6),
            "niche_count": len(niche_archive),
            "score": round(scores[best_idx], 6)
        }
        rows.append(report_row)
        print(f"Gen {gen:2} | Phase: {phase:12} | Profit: {report_row['profit']:+.4f} | Sortino: {report_row['sharpe_like']:.3f} | Niches: {report_row['niche_count']:3}")

    # Save
    output_dir = Path(__file__).resolve().parents[1] / "outputs" / "reports"
    output_dir.mkdir(parents=True, exist_ok=True)
    with open(output_dir / f"ecology_v2_1_seed{args.seed}.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=report_row.keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f"Ecology V2.1 Training Complete.")

if __name__ == "__main__":
    main()
