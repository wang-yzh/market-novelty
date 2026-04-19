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
from ecology import NicheArchive, ScoredMotifBank

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--generations", type=int, default=60)
    parser.add_argument("--population", type=int, default=32)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    
    rng = np.random.default_rng(args.seed)
    env = EldritchMarketEnv(window_size=10, max_steps=200)
    encoder = EldritchStateEncoder(window_size=6)
    
    population = [QAgent(encoder.n_states, env.n_actions, rng) for _ in range(args.population)]
    archive = NoveltyArchive(size=150, max_items=400)
    replay_bank = SuccessReplayBank(max_items=200)
    niche_archive = NicheArchive(max_cells=128)
    motif_bank = ScoredMotifBank(max_items=160)
    hall_of_fame = [agent.clone() for agent in population[:6]]
    
    schedule = ("anchored_explore", "operate", "free_explore", "operate", "fast_replay")
    phase_idx = 0
    phase_age = 0
    phase_len = 4
    bootstrap_patience = 8
    fast_success_count = 0
    rows = []
    
    print(f"--- MOTIF BOOTSTRAP REPLAY v3 BENCHMARK ---")
    print(f"States: {encoder.n_states} | Cold-start Bootstrap Enabled")
    
    for gen in range(args.generations):
        phase = schedule[phase_idx]
        bootstrap_enabled = fast_success_count == 0 and gen >= bootstrap_patience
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
                        kind = motif_bank.add_rollout(rollout, 200)
                        if kind == "confirmed_fast": fast_success_count += 1
                        if kind and kind.startswith("confirmed"): replay_bank.add(rollout)
                        break

        # Evaluation & Contract Metrics
        scores, profits, drawdowns, sharpes, turnovers = [], [], [], [], []
        for agent in population:
            eval_e, eval_dds, eval_sharpes, eval_turnovers = [], [], [], []
            for i in range(8):
                obs = env.reset(seed=9000 + i)
                done = False
                eqs = [1.0]
                pos_chg = 0
                last_pos = 0
                while not done:
                    state = encoder.encode(obs)
                    action = agent.act(state, 0.0)
                    if action != last_pos: pos_chg += 1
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
            novelty = archive.trajectory_novelty(positions)
            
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
            "method": "motif_bootstrap_replay_v3",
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

    # Save
    output_dir = Path(__file__).resolve().parents[1] / "outputs" / "reports"
    output_dir.mkdir(parents=True, exist_ok=True)
    with open(output_dir / f"bootstrap_v3_seed{args.seed}.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=report_row.keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f"Bootstrap Training Complete. Report saved.")

if __name__ == "__main__":
    main()
