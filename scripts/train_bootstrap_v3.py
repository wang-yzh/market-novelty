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
from replay import SuccessReplayBank
from ecology import ScoredMotifBank

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--generations", type=int, default=60)
    parser.add_argument("--population", type=int, default=32)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--window-size", type=int, default=10)
    parser.add_argument("--encoder-window-size", type=int, default=6)
    parser.add_argument("--max-steps", type=int, default=200)
    parser.add_argument("--eval-seeds", type=int, default=8)
    args = parser.parse_args()
    
    rng = np.random.default_rng(args.seed)
    env = EldritchMarketEnv(window_size=args.window_size, max_steps=args.max_steps)
    encoder = EldritchStateEncoder(window_size=args.encoder_window_size)
    
    population = [QAgent(encoder.n_states, env.n_actions, rng) for _ in range(args.population)]
    archive = NoveltyArchive(size=150, max_items=400)
    replay_bank = SuccessReplayBank(max_items=200)
    motif_bank = ScoredMotifBank(max_items=160)
    
    schedule = ("anchored_explore", "operate", "free_explore", "operate", "fast_replay")
    phase_idx = 0
    phase_age = 0
    phase_len = 4
    bootstrap_patience = 8
    fast_success_count = 0
    rows = []
    
    print("--- MOTIF BOOTSTRAP REPLAY v3 BENCHMARK ---")
    print(f"States: {encoder.n_states} | Cold-start Bootstrap Enabled")
    
    for gen in range(args.generations):
        phase = schedule[phase_idx]
        is_explore = phase.endswith("explore")
        is_anchored = phase.startswith("anchored")
        
        for idx, agent in enumerate(population):
            # Anchored: reinforcement
            if is_anchored and len(motif_bank) > 0:
                motif_bank.reinforce(agent, rng, passes=4, reward=0.07)
                
            for ep in range(2):
                obs = env.reset(seed=args.seed + gen*1000 + idx*10 + ep)
                state = encoder.encode(obs)
                states, positions, actions, rewards = [state], [(state, 0)], [], []
                while True:
                    epsilon = 0.28 if is_anchored else (0.44 if is_explore else 0.12)
                    action = agent.act(state, epsilon)
                    next_obs, reward, done, info = env.step(action)
                    next_state = encoder.encode(next_obs)
                    
                    if is_explore:
                        reward += 0.05 * archive.position_bonus((next_state % 50, next_state // 50))
                        
                    agent.update(state, action, reward, next_state, done)
                    actions.append(action)
                    rewards.append(reward)
                    states.append(next_state)
                    positions.append((next_state % 50, next_state // 50))
                    state = next_state
                    if done:
                        # Total reward in our Rollout convention is cumulative equity return
                        rollout = Rollout(states, positions, actions, rewards, info["success"], len(actions), info["equity"]-1.0)
                        archive.add(positions, info["success"])
                        kind = motif_bank.add_rollout(rollout, env.max_steps)
                        if kind == "confirmed_fast":
                            fast_success_count += 1
                        if kind and kind.startswith("confirmed"):
                            replay_bank.add(rollout)
                        break

        # Evaluation & Contract Metrics
        scores, profits, drawdowns, sharpes, turnovers = [], [], [], [], []
        for agent in population:
            eval_e, eval_dds, eval_sharpes, eval_turnovers = [], [], [], []
            for i in range(args.eval_seeds):
                obs = env.reset(seed=9000 + i)
                done = False
                eqs = [1.0]
                pos_chg = 0
                last_pos = 0
                while not done:
                    state = encoder.encode(obs)
                    action = agent.act(state, 0.0)
                    if action != last_pos:
                        pos_chg += 1
                    last_pos = action
                    obs, reward, done, info = env.step(action)
                    eqs.append(info["equity"])
                
                eval_e.append(info["equity"])
                peaks = np.maximum.accumulate(eqs)
                eval_dds.append(np.max((peaks - eqs) / peaks))
                rets = np.diff(eqs) / eqs[:-1]
                eval_sharpes.append(np.mean(rets) / np.std(rets) if np.std(rets) > 0 else 0)
                eval_turnovers.append(pos_chg / len(eqs))
            
            avg_e = np.mean(eval_e)
            success_rate = sum(1 for e in eval_e if e > 1.05) / 8
            
            # Fitness: Survival + Profit + Motif Reuse Bonus
            score = (avg_e - 1.0) + 0.2 * success_rate + 0.05 * min(1.0, len(motif_bank)/20.0)
            scores.append(score)
            profits.append(avg_e - 1.0)
            drawdowns.append(np.mean(eval_dds))
            sharpes.append(np.mean(eval_sharpes))
            turnovers.append(np.mean(eval_turnovers))
            
        population = evolve_population(population, scores, rng, elite_frac=0.25, mutation_scale=0.08)
        
        if phase == "fast_replay":
            for agent in population:
                replay_bank.reinforce(agent, rng, passes=6, reward=0.12)
                motif_bank.reinforce(agent, rng, passes=4, reward=0.09)
                
        phase_age += 1
        if phase_age >= phase_len:
            phase_idx = (phase_idx + 1) % len(schedule)
            phase_age = 0
            
        best_idx = np.argmax(scores)
        report_row = {
            "method": "market_motif_bootstrap_replay_v3",
            "seed": args.seed,
            "generation": gen,
            "profit": round(profits[best_idx], 6),
            "drawdown": round(drawdowns[best_idx], 6),
            "sharpe_like": round(sharpes[best_idx], 6),
            "turnover": round(turnovers[best_idx], 6),
            "motif_count": len(motif_bank),
            "niche_count": 0,
            "score": round(scores[best_idx], 6)
        }
        rows.append(report_row)
        
        print(f"Gen {gen:2} | Phase: {phase:16} | Profit: {report_row['profit']:+.4f} | Motifs: {report_row['motif_count']:3} (C:{motif_bank.kind_count('candidate')})")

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
        "bootstrap_patience": bootstrap_patience,
    }
    csv_path, _meta_path = write_market_report(report_dir, f"bootstrap_v3_seed{args.seed}", rows, metadata)
    checkpoint_dir = Path(__file__).resolve().parents[1] / "outputs" / "checkpoints_bootstrap_v3"
    checkpoint_path = save_agent_checkpoint(
        checkpoint_dir,
        "best_bootstrap_v3_agent.pkl",
        population[np.argmax(scores)],
    )
    print(f"Bootstrap training complete. Report saved to {csv_path}")
    print(f"Agent saved to {checkpoint_path}")

if __name__ == "__main__":
    main()
