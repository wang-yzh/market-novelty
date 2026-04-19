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
from evolution import evolve_population, EvalResult
from novelty import NoveltyArchive
from ecology_v2_2 import EcologyV22Archive
from ecology import ScoredMotifBank

def calculate_sortino(equities: list[float]) -> float:
    rets = np.diff(equities) / equities[:-1]
    downside_rets = rets[rets < 0]
    if len(downside_rets) == 0: return np.mean(rets) / 1e-7
    return np.mean(rets) / (np.std(downside_rets) + 1e-9)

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
    niche_archive = EcologyV22Archive(max_cells=128)
    motif_bank = ScoredMotifBank(max_items=200)
    hall_of_fame = [agent.clone() for agent in population[:6]]
    
    # Schedule with EXPLORATION PULSES
    schedule = ("radiation", "niche", "exploration_pulse", "bottleneck", "consolidation")
    phase_idx = 0
    phase_age = 0
    phase_len = 4
    rows = []
    
    print(f"--- CYCLIC ECOLOGY V2.2 (EXPLORATORY QUEST) ---")
    print(f"Philosophy: Exploration as the Foundation of Optimality")
    
    for gen in range(args.generations):
        phase = schedule[phase_idx]
        
        # 1. Training with High Curiosity Weight in specific phases
        for idx, agent in enumerate(population):
            for ep in range(2):
                obs = env.reset(seed=args.seed + gen*1000 + idx*10 + ep)
                state = encoder.encode(obs)
                states, actions, rewards = [state], [], []
                
                while True:
                    # Very high epsilon in pulses to break stagnation
                    epsilon = 0.50 if phase == "exploration_pulse" else (0.35 if phase == "radiation" else 0.12)
                    action = agent.act(state, epsilon)
                    next_obs, reward, done, info = env.step(action)
                    next_state = encoder.encode(next_obs)
                    
                    if phase in ["radiation", "exploration_pulse"]:
                        # Curiosity drive
                        reward += 0.08 * archive.position_bonus((next_state % 50, next_state // 50))
                    
                    agent.update(state, action, reward, next_state, done)
                    actions.append(action)
                    rewards.append(reward)
                    states.append(next_state)
                    state = next_state
                    if done:
                        r = Rollout(states, [], actions, rewards, info["success"], len(actions), info["equity"]-1.0)
                        archive.add([(s % 50, s // 50) for s in states], info["success"])
                        motif_bank.add_rollout(r, 200)
                        
                        # Add with NOVELTY tracking
                        novelty = archive.trajectory_novelty([(s % 50, s // 50) for s in states])
                        niche_archive.add(agent, r, info["equity"]-1.0, novelty, info["regime"], 200)
                        break

        # 2. Evaluation with Integrated Curiosity
        scores, profits, sharpes, novelties = [], [], [], []
        for agent in population:
            eval_e, eval_sortinos, eval_novs = [], [], []
            for i in range(5):
                obs = env.reset(seed=9000 + i)
                done = False
                eqs = [1.0]
                states_eval = []
                while not done:
                    s = encoder.encode(obs)
                    states_eval.append((s % 50, s // 50))
                    action = agent.act(s, 0.0)
                    obs, reward, done, info = env.step(action)
                    eqs.append(info["equity"])
                eval_e.append(info["equity"])
                eval_sortinos.append(calculate_sortino(eqs))
                eval_novs.append(archive.trajectory_novelty(states_eval))
            
            avg_p = np.mean(eval_e) - 1.0
            avg_s = np.mean(eval_sortinos)
            avg_n = np.mean(eval_novs)
            
            # INTEGRATED FITNESS: Survival + Profit + ALPHA-CURIOSITY
            fitness = avg_p + 0.10 * avg_s + 0.15 * avg_n
            scores.append(fitness)
            profits.append(avg_p)
            sharpes.append(avg_s)
            novelties.append(avg_n)
            
        # 3. Dynamic Bottleneck Transition
        if phase == "bottleneck":
            next_pop = []
            # High-intensity exploration sampling
            samples = niche_archive.sample_for_exploration(rng, args.population)
            for a, scale in samples:
                child = a.clone()
                # Mutation is proportional to niche age!
                child.mutate(scale=0.08 * scale, rate=0.08 * scale)
                next_pop.append(child)
            population = next_pop[:args.population]
        else:
            population = evolve_population(population, scores, rng, elite_frac=0.25, mutation_scale=0.09)

        if phase == "consolidation":
            for agent in population:
                motif_bank.reinforce(agent, rng, passes=6, reward=0.10)
        
        # Advance Phase
        phase_age += 1
        if phase_age >= phase_len:
            phase_idx = (phase_idx + 1) % len(schedule)
            phase_age = 0
            
        best_idx = np.argmax(scores)
        report_row = {
            "method": "cyclic_ecology_v2_2_quest",
            "seed": args.seed,
            "generation": gen,
            "profit": round(profits[best_idx], 6),
            "sharpe_like": round(sharpes[best_idx], 6),
            "niche_count": len(niche_archive),
            "score": round(scores[best_idx], 6)
        }
        rows.append(report_row)
        print(f"Gen {gen:2} | Phase: {phase:17} | Profit: {report_row['profit']:+.4f} | Nov: {novelties[best_idx]:.3f} | Niches: {report_row['niche_count']:3}")

    # Save
    import csv
    output_dir = Path(__file__).resolve().parents[1] / "outputs" / "reports"
    output_dir.mkdir(parents=True, exist_ok=True)
    with open(output_dir / f"ecology_v2_2_quest_seed{args.seed}.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=report_row.keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f"Ecology V2.2 Quest Complete.")

if __name__ == "__main__":
    main()
