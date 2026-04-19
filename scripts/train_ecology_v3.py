from __future__ import annotations
import sys
from pathlib import Path

# Add src to sys.path
sys.path.append(str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import argparse
from market.env_v3 import EldritchMarketEnv
from market.encoders_v3 import EldritchStateEncoder
from market.reporting import save_agent_checkpoint, write_market_report
from agents import QAgent, Rollout
from evolution import evolve_population
from novelty import NoveltyArchive
from ecology import NicheArchive, MotifBank

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--generations", type=int, default=60)
    parser.add_argument("--population", type=int, default=36) # Increased population for ecology
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--window-size", type=int, default=10)
    parser.add_argument("--encoder-window-size", type=int, default=6)
    parser.add_argument("--max-steps", type=int, default=250)
    parser.add_argument("--eval-seeds", type=int, default=5)
    args = parser.parse_args()
    
    rng = np.random.default_rng(args.seed)
    env = EldritchMarketEnv(window_size=args.window_size, max_steps=args.max_steps)
    encoder = EldritchStateEncoder(window_size=args.encoder_window_size)
    
    population = [QAgent(encoder.n_states, env.n_actions, rng) for _ in range(args.population)]
    archive = NoveltyArchive(size=150, max_items=500)
    niche_archive = NicheArchive(max_cells=128)
    motif_bank = MotifBank(max_items=128)
    hall_of_fame = [agent.clone() for agent in population[:6]]
    stress_survivors = []
    rows = []
    
    # Advanced Ecology Schedule
    schedule = ("radiation", "niche", "stress", "bottleneck", "consolidation")
    phase_idx = 0
    phase_age = 0
    phase_len = 4
    
    print("--- CYCLIC ECOLOGY v3 TRAINING ---")
    print(f"States: {encoder.n_states} | Phase Flow: {schedule}")
    
    for gen in range(args.generations):
        phase = schedule[phase_idx]
        
        if phase == "radiation":
            scores = []
            for idx, agent in enumerate(population):
                rollout_scores = []
                for ep in range(2):
                    obs = env.reset(seed=args.seed + gen*1000 + idx*10 + ep)
                    state = encoder.encode(obs)
                    states, positions, actions, rewards = [state], [(state,0)], [], []
                    while True:
                        action = agent.act(state, 0.45) # High exploration
                        next_obs, reward, done, info = env.step(action)
                        next_state = encoder.encode(next_obs)
                        
                        # Aggressive novelty bonus
                        reward += 0.06 * archive.position_bonus((next_state % 50, next_state // 50))
                        agent.update(state, action, reward, next_state, done)
                        
                        actions.append(action)
                        rewards.append(reward)
                        states.append(next_state)
                        positions.append((next_state % 50, next_state // 50))
                        state = next_state
                        if done:
                            r = Rollout(states, positions, actions, rewards, info["success"], len(actions), sum(rewards))
                            archive.add(positions, info["success"])
                            niche_archive.add(agent, r, info["equity"]-1.0, env.max_steps)
                            rollout_scores.append(archive.trajectory_novelty(positions) + 0.1 * info["equity"])
                            break
                scores.append(np.mean(rollout_scores))
            population = evolve_population(population, scores, rng, mutation_scale=0.15)
            population[:len(hall_of_fame)] = [a.clone() for a in hall_of_fame]

        elif phase == "niche":
            scores = []
            for agent in population:
                obs = env.reset(seed=args.seed + gen*10)
                done = False
                while not done:
                    state = encoder.encode(obs)
                    action = agent.act(state, 0.1)
                    obs, reward, done, info = env.step(action)
                score = info["equity"] - 1.0 + 0.05 * len(niche_archive)
                niche_archive.add(agent, Rollout([0], [(0,0)], [], [], info["success"], 1, 0), score, env.max_steps)
                scores.append(score)
            niche_elites = niche_archive.best(args.population // 4)
            population = evolve_population(population, scores, rng, mutation_scale=0.08)
            population[:len(niche_elites)] = niche_elites[:len(population)]

        elif phase == "stress":
            # Test in harder conditions
            scores = []
            for idx, agent in enumerate(population):
                # 10 test seeds, average survival
                eval_equity = []
                for i in range(10):
                    obs = env.reset(seed=8000 + i)
                    done = False
                    while not done:
                        state = encoder.encode(obs)
                        action = agent.act(state, 0.05)
                        obs, reward, done, info = env.step(action)
                    eval_equity.append(info["equity"])
                score = np.mean(eval_equity)
                scores.append(score)
            
            order = np.argsort(scores)[::-1]
            stress_survivors = [population[i].clone() for i in order[:args.population // 4]]
            population = evolve_population(population, scores, rng, mutation_scale=0.05)

        elif phase == "bottleneck":
            # Reconstruct population from best sources
            next_pop = [a.clone() for a in stress_survivors]
            next_pop.extend(niche_archive.sample(rng, args.population // 3))
            next_pop.extend([a.clone() for a in hall_of_fame])
            while len(next_pop) < args.population:
                next_pop.append(QAgent(encoder.n_states, env.n_actions, rng))
            population = next_pop[:args.population]

        elif phase == "consolidation":
            # Traditional exploitation with Motif reinforcement
            for agent in population:
                for ep in range(4):
                    obs = env.reset(seed=args.seed + gen*10)
                    state = encoder.encode(obs)
                    while True:
                        action = agent.act(state, 0.1)
                        next_obs, reward, done, info = env.step(action)
                        next_state = encoder.encode(next_obs)
                        agent.update(state, action, reward, next_state, done)
                        if done:
                            if info["success"]:
                                r = Rollout([], [], [action], [reward], True, 1, reward)
                                motif_bank.add_success(r)
                            break
                        state = next_state
                motif_bank.reinforce(agent, rng, passes=5)
            
            results = []
            for agent in population:
                obs = env.reset(seed=args.seed)
                done = False
                while not done:
                    obs, reward, done, info = env.step(agent.act(encoder.encode(obs), 0.0))
                results.append(info["equity"])
            population = evolve_population(population, results, rng, mutation_scale=0.02)

        # Update Hall of Fame and Collect Contract Metrics
        eval_scores = []
        profits, drawdowns, sharpes, turnovers = [], [], [], []
        for agent in population:
            agent_profits, agent_dds, agent_sharpes, agent_turnovers = [], [], [], []
            for i in range(args.eval_seeds):
                obs = env.reset(seed=9500+i)
                done = False
                equities = [1.0]
                pos_changes = 0
                last_pos = 0
                while not done:
                    action = agent.act(encoder.encode(obs), 0.0)
                    if action != last_pos:
                        pos_changes += 1
                    last_pos = action
                    obs, r, done, info = env.step(action)
                    equities.append(info["equity"])
                
                final_p = info["equity"] - 1.0
                agent_profits.append(final_p)
                peaks = np.maximum.accumulate(equities)
                agent_dds.append(np.max((peaks - equities) / peaks))
                rets = np.diff(equities) / equities[:-1]
                agent_sharpes.append(np.mean(rets) / np.std(rets) if np.std(rets) > 0 else 0)
                agent_turnovers.append(pos_changes / len(equities))
            
            avg_p = np.mean(agent_profits)
            eval_scores.append(avg_p + 0.1) # Score includes a base survival/niche bonus
            profits.append(avg_p)
            drawdowns.append(np.mean(agent_dds))
            sharpes.append(np.mean(agent_sharpes))
            turnovers.append(np.mean(agent_turnovers))
        
        hof_order = np.argsort(eval_scores)[::-1]
        hall_of_fame = [population[i].clone() for i in hof_order[:6]]
        
        best_idx = np.argmax(eval_scores)
        report_row = {
            "method": "market_cyclic_ecology_v3",
            "seed": args.seed,
            "generation": gen,
            "profit": round(profits[best_idx], 6),
            "drawdown": round(drawdowns[best_idx], 6),
            "sharpe_like": round(sharpes[best_idx], 6),
            "turnover": round(turnovers[best_idx], 6),
            "motif_count": len(motif_bank.items),
            "niche_count": len(niche_archive),
            "score": round(eval_scores[best_idx], 6)
        }
        rows.append(report_row)
        
        phase_age += 1
        if phase_age >= phase_len:
            phase_idx = (phase_idx + 1) % len(schedule)
            phase_age = 0
            
        print(f"Gen {gen:2} | Phase: {phase:12} | Profit: {report_row['profit']:+.4f} | Niches: {report_row['niche_count']:3}")

    report_dir = Path(__file__).resolve().parents[1] / "outputs" / "reports"
    metadata = {
        "method": report_row["method"],
        "seed": args.seed,
        "state_space": encoder.n_states,
        "population": args.population,
        "generations": args.generations,
        "eval_seeds": args.eval_seeds,
        "window_size": args.window_size,
        "encoder_window_size": args.encoder_window_size,
        "env_max_steps": env.max_steps,
        "schedule": schedule,
    }
    csv_path, _meta_path = write_market_report(report_dir, f"ecology_v3_seed{args.seed}", rows, metadata)

    checkpoint_dir = Path(__file__).resolve().parents[1] / "outputs" / "checkpoints_ecology"
    checkpoint_path = save_agent_checkpoint(checkpoint_dir, "best_ecology_agent.pkl", hall_of_fame[0])
    print(f"Ecology training complete. Report saved to {csv_path}")
    print(f"Agent saved to {checkpoint_path}")

if __name__ == "__main__":
    main()
