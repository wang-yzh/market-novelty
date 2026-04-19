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
from replay import SuccessReplayBank
from ecology_v2 import EcologyV2Archive
from ecology import ScoredMotifBank

def calculate_sortino(equities: list[float]) -> float:
    rets = np.diff(equities) / equities[:-1]
    downside_rets = rets[rets < 0]
    if len(downside_rets) == 0: return np.mean(rets) / 1e-6
    return np.mean(rets) / np.std(downside_rets)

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
    motif_bank = ScoredMotifBank(max_items=160)
    hall_of_fame = [agent.clone() for agent in population[:6]]
    
    # Advanced Ecology Schedule
    schedule = ("radiation", "niche", "stress", "bottleneck", "alpha_consolidation")
    phase_idx = 0
    phase_age = 0
    phase_len = 4
    rows = []
    
    print(f"--- CYCLIC ECOLOGY V2 (ALPHA SPECIALIST) ---")
    print(f"New Features: Regime-Aware Niches | Sortino Fitness | Anti-Crowding")
    
    for gen in range(args.generations):
        phase = schedule[phase_idx]
        
        # 1. Training with Regime-Aware Feedback
        for idx, agent in enumerate(population):
            for ep in range(2):
                obs = env.reset(seed=args.seed + gen*1000 + idx*10 + ep)
                state = encoder.encode(obs)
                states, actions, rewards = [state], [], []
                while True:
                    # Adaptive epsilon: Higher for crowded niches (future improvement)
                    action = agent.act(state, 0.40 if phase == "radiation" else 0.15)
                    next_obs, reward, done, info = env.step(action)
                    next_state = encoder.encode(next_obs)
                    
                    if phase == "radiation":
                        reward += 0.06 * archive.position_bonus((next_state % 50, next_state // 50))
                    
                    agent.update(state, action, reward, next_state, done)
                    actions.append(action)
                    rewards.append(reward)
                    states.append(next_state)
                    state = next_state
                    if done:
                        r = Rollout(states, [], actions, rewards, info["success"], len(actions), info["equity"]-1.0)
                        archive.add([(s % 50, s // 50) for s in states], info["success"])
                        motif_bank.add_rollout(r, 200)
                        # Add to V2 Archive with Regime Awareness
                        niche_archive.add(agent, r, info["equity"]-1.0, info["regime"], 200)
                        break

        # 2. Evaluation with Alpha Focus
        scores, profits, drawdowns, sharpes = [], [], [], []
        for agent in population:
            eval_e, eval_dds, eval_sortinos = [], [], []
            regime_performance = {}
            for i in range(8):
                obs = env.reset(seed=9000 + i)
                done = False
                eqs = [1.0]
                while not done:
                    action = agent.act(encoder.encode(obs), 0.0)
                    obs, reward, done, info = env.step(action)
                    eqs.append(info["equity"])
                
                eval_e.append(info["equity"])
                peaks = np.maximum.accumulate(eqs)
                eval_dds.append(np.max((peaks - eqs) / peaks))
                eval_sortinos.append(calculate_sortino(eqs))
            
            avg_p = np.mean(eval_e) - 1.0
            avg_sortino = np.mean(eval_sortinos)
            
            # Score = Profit + Sortino Bonus + Diversity Bonus
            fitness = avg_p + 0.15 * avg_sortino
            scores.append(fitness)
            profits.append(avg_p)
            drawdowns.append(np.mean(eval_dds))
            sharpes.append(avg_sortino)
            
        # 3. Evolution Phase Logic
        if phase == "bottleneck":
            # REVOLUTION: Preserve the best for each regime
            next_pop = []
            for regime in ["BULL", "BEAR", "SHAKE", "STABLE"]:
                next_pop.extend(niche_archive.best_by_regime(regime, 3))
            
            # Fill the rest from HOF and Archive Sample
            next_pop.extend(niche_archive.sample(rng, args.population // 3))
            next_pop.extend([a.clone() for a in hall_of_fame])
            while len(next_pop) < args.population:
                next_pop.append(QAgent(encoder.n_states, env.n_actions, rng))
            population = next_pop[:args.population]
        else:
            population = evolve_population(population, scores, rng, elite_frac=0.25, mutation_scale=0.08)

        if phase == "alpha_consolidation":
            for agent in population:
                motif_bank.reinforce(agent, rng, passes=6, reward=0.10)
        
        # Update HOF (Top Sortino performers)
        hof_order = np.argsort(sharpes)[::-1]
        hall_of_fame = [population[i].clone() for i in hof_order[:6]]
        
        # Advance Phase
        phase_age += 1
        if phase_age >= phase_len:
            phase_idx = (phase_idx + 1) % len(schedule)
            phase_age = 0
            
        best_idx = np.argmax(scores)
        report_row = {
            "method": "cyclic_ecology_v2_alpha",
            "seed": args.seed,
            "generation": gen,
            "profit": round(profits[best_idx], 6),
            "drawdown": round(drawdowns[best_idx], 6),
            "sharpe_like": round(sharpes[best_idx], 6),
            "turnover": 0.0, # Will calc in evaluation if needed
            "motif_count": len(motif_bank),
            "niche_count": len(niche_archive),
            "score": round(scores[best_idx], 6)
        }
        rows.append(report_row)
        print(f"Gen {gen:2} | Phase: {phase:12} | Profit: {report_row['profit']:+.4f} | Sortino: {report_row['sharpe_like']:.3f} | Niches: {report_row['niche_count']:3}")

    # Final Save Report
    import csv
    output_dir = Path(__file__).resolve().parents[1] / "outputs" / "reports"
    output_dir.mkdir(parents=True, exist_ok=True)
    with open(output_dir / f"ecology_v2_alpha_seed{args.seed}.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=report_row.keys())
        writer.writeheader()
        writer.writerows(rows)

    output_ckpt = Path(__file__).resolve().parents[1] / "outputs" / "checkpoints_ecology_v2"
    output_ckpt.mkdir(parents=True, exist_ok=True)
    with open(output_ckpt / "best_alpha_agent.pkl", "wb") as f:
        pickle.dump(hall_of_fame[0], f)
    print(f"Ecology V2 Training Complete. Best Alpha agent saved.")

if __name__ == "__main__":
    main()
