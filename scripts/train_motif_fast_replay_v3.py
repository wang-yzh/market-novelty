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
from evolution import evolve_population, EvalResult
from novelty import NoveltyArchive
from replay import SuccessReplayBank
from ecology import MotifBank

def _fast_success_threshold(max_steps: int) -> int:
    # Target very fast moves: 15% of max window
    return max(10, int(max_steps * 0.15))

def _add_fast_success(max_steps, replay_bank, motif_bank, rollout) -> bool:
    if not rollout.success:
        return False
    if rollout.steps > _fast_success_threshold(max_steps):
        return False
    replay_bank.add(rollout)
    motif_bank.add_success(rollout)
    return True

def _fast_result_score(result: EvalResult, motif_count: int, novelty: float, max_steps: int) -> float:
    speed = 1.0 - min(result.avg_steps, max_steps) / max_steps
    motif_reuse = min(1.0, motif_count / 40.0)
    success_gate = result.success_rate**1.5
    # Stability is a proxy for robust trading
    return 0.40 * success_gate + 0.35 * speed + 0.15 * motif_reuse + 0.10 * novelty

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
    motif_bank = MotifBank(max_items=160)
    rows = []
    
    schedule = ("anchored_explore", "operate", "free_explore", "operate", "fast_replay")
    phase_idx = 0
    phase_age = 0
    phase_len = 4
    
    print("--- MOTIF FAST REPLAY v3 BENCHMARK ---")
    print(f"States: {encoder.n_states} | Motif-based Anchoring Enabled")
    
    for gen in range(args.generations):
        phase = schedule[phase_idx]
        is_explore = phase.endswith("explore")
        is_anchored = phase.startswith("anchored")
        
        for idx, agent in enumerate(population):
            # Anchoring: reinforce with motifs before exploring
            if is_anchored and len(motif_bank.items) > 0:
                motif_bank.reinforce(agent, rng, passes=4, reward=0.08)
                
            for ep in range(2):
                obs = env.reset(seed=args.seed + gen*1000 + idx*10 + ep)
                state = encoder.encode(obs)
                states, positions, actions, rewards = [state], [(state, 0)], [], []
                
                while True:
                    epsilon = 0.25 if is_anchored else (0.42 if is_explore else 0.12)
                    action = agent.act(state, epsilon)
                    next_obs, reward, done, info = env.step(action)
                    next_state = encoder.encode(next_obs)
                    
                    if is_explore:
                        # Exploration bonus
                        reward += 0.05 * archive.position_bonus((next_state % 50, next_state // 50))
                        
                    agent.update(state, action, reward, next_state, done)
                    actions.append(action)
                    rewards.append(reward)
                    states.append(next_state)
                    positions.append((next_state % 50, next_state // 50))
                    state = next_state
                    if done:
                        rollout = Rollout(states, positions, actions, rewards, info["success"], len(actions), sum(rewards))
                        archive.add(positions, info["success"])
                        _add_fast_success(env.max_steps, replay_bank, motif_bank, rollout)
                        break

        # Evaluation and Contract Metrics
        scores = []
        profits, drawdowns, sharpes, turnovers = [], [], [], []
        for agent in population:
            eval_results, eval_dds, eval_sharpes, eval_turnovers = [], [], [], []
            for i in range(args.eval_seeds):
                obs = env.reset(seed=9000 + i)
                done = False
                equities = [1.0]
                pos_changes = 0
                last_pos = 0
                while not done:
                    state = encoder.encode(obs)
                    action = agent.act(state, 0.0)
                    if action != last_pos:
                        pos_changes += 1
                    last_pos = action
                    obs, reward, done, info = env.step(action)
                    equities.append(info["equity"])
                
                final_e = info["equity"]
                eval_results.append(final_e)
                peaks = np.maximum.accumulate(equities)
                eval_dds.append(np.max((peaks - equities) / peaks))
                rets = np.diff(equities) / equities[:-1]
                eval_sharpes.append(np.mean(rets) / np.std(rets) if np.std(rets) > 0 else 0)
                eval_turnovers.append(pos_changes / len(equities))
            
            avg_equity = float(np.mean(eval_results))
            avg_p = avg_equity - 1.0
            success_rate = sum(1 for e in eval_results if e > 1.05) / 8
            dummy_rollout = Rollout([0], [(0, 0)], [], [], False, 0, 0.0)
            dummy_res = EvalResult(success_rate, 100.0, 0.0, avg_equity, dummy_rollout)
            novelty = archive.trajectory_novelty(positions)
            
            scores.append(_fast_result_score(dummy_res, len(motif_bank.items), novelty, env.max_steps))
            profits.append(avg_p)
            drawdowns.append(np.mean(eval_dds))
            sharpes.append(np.mean(eval_sharpes))
            turnovers.append(np.mean(eval_turnovers))
            
        population = evolve_population(population, scores, rng, elite_frac=0.25, mutation_scale=0.08)
        
        if phase == "fast_replay":
            for agent in population:
                replay_bank.reinforce(agent, rng, passes=6, reward=0.12)
                motif_bank.reinforce(agent, rng, passes=4, reward=0.10)
                
        phase_age += 1
        if phase_age >= phase_len:
            phase_idx = (phase_idx + 1) % len(schedule)
            phase_age = 0
            
        best_idx = np.argmax(scores)
        report_row = {
            "method": "market_motif_fast_replay_v3",
            "seed": args.seed,
            "generation": gen,
            "profit": round(profits[best_idx], 6),
            "drawdown": round(drawdowns[best_idx], 6),
            "sharpe_like": round(sharpes[best_idx], 6),
            "turnover": round(turnovers[best_idx], 6),
            "motif_count": len(motif_bank.items),
            "niche_count": 0,
            "score": round(scores[best_idx], 6)
        }
        rows.append(report_row)
        print(f"Gen {gen:2} | Phase: {phase:16} | Profit: {report_row['profit']:+.4f} | Motifs: {report_row['motif_count']:3}")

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
    csv_path, _meta_path = write_market_report(report_dir, f"motif_fast_v3_seed{args.seed}", rows, metadata)
    checkpoint_dir = Path(__file__).resolve().parents[1] / "outputs" / "checkpoints_motif_fast"
    checkpoint_path = save_agent_checkpoint(
        checkpoint_dir,
        "best_motif_fast_agent.pkl",
        population[np.argmax(scores)],
    )
    print(f"Motif-fast-replay training complete. Report saved to {csv_path}")
    print(f"Agent saved to {checkpoint_path}")

if __name__ == "__main__":
    main()
