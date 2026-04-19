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

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--generations", type=int, default=60)
    parser.add_argument("--population", type=int, default=32)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--window-size", type=int, default=10)
    parser.add_argument("--encoder-window-size", type=int, default=6)
    parser.add_argument("--max-steps", type=int, default=250)
    parser.add_argument("--eval-seeds", type=int, default=10)
    args = parser.parse_args()
    
    rng = np.random.default_rng(args.seed)
    env = EldritchMarketEnv(window_size=args.window_size, max_steps=args.max_steps)
    encoder = EldritchStateEncoder(window_size=args.encoder_window_size) # Advanced v3 encoder
    
    population = [QAgent(encoder.n_states, env.n_actions, rng) for _ in range(args.population)]
    archive = NoveltyArchive(size=150, max_items=500)
    replay_bank = SuccessReplayBank(max_items=300)
    rows = []
    
    schedule = ("explore", "operate", "replay")
    phase_idx = 0
    phase_age = 0
    
    print("--- ELDRITCH MARKET v3 BENCHMARK ---")
    print(f"States: {encoder.n_states} | Env: Fractal + Jump + Reflexivity")
    
    for gen in range(args.generations):
        phase = schedule[phase_idx]
        
        for idx, agent in enumerate(population):
            for ep in range(2):
                obs = env.reset(seed=args.seed + gen*1000 + idx*10 + ep)
                state = encoder.encode(obs)
                states, positions, actions, rewards = [state], [(state, 0)], [], []
                
                while True:
                    epsilon = 0.40 if phase == "explore" else 0.15
                    action = agent.act(state, epsilon)
                    next_obs, reward, done, info = env.step(action)
                    next_state = encoder.encode(next_obs)
                    
                    if phase == "explore":
                        # Trajectory-based novelty bonus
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
                        if info["success"]:
                            replay_bank.add(rollout)
                        break

        # Robustness Evaluation
        scores = []
        profits, drawdowns, sharpes, turnovers = [], [], [], []
        survival_count = 0
        for agent in population:
            eval_profits, eval_drawdowns, eval_sharpes, eval_turnovers = [], [], [], []
            survived = 0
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
                
                final_p = info["equity"] - 1.0
                eval_profits.append(final_p)
                
                # Drawdown
                peaks = np.maximum.accumulate(equities)
                dd = (peaks - equities) / peaks
                eval_drawdowns.append(np.max(dd))
                
                # Sharpe-like
                rets = np.diff(equities) / equities[:-1]
                s = np.mean(rets) / np.std(rets) if np.std(rets) > 0 else 0
                eval_sharpes.append(s)
                eval_turnovers.append(pos_changes / len(equities))
                
                if info["equity"] > 0.4:
                    survived += 1
            
            avg_profit = np.mean(eval_profits)
            avg_dd = np.mean(eval_drawdowns)
            avg_s = np.mean(eval_sharpes)
            avg_t = np.mean(eval_turnovers)
            
            scores.append(avg_profit + 0.2 * (survived / args.eval_seeds))
            profits.append(avg_profit)
            drawdowns.append(avg_dd)
            sharpes.append(avg_s)
            turnovers.append(avg_t)
            survival_count += survived
            
        population = evolve_population(population, scores, rng, elite_frac=0.25, mutation_scale=0.1)
        
        if phase == "replay":
            for agent in population:
                replay_bank.reinforce(agent, rng, passes=4, reward=0.08)
                
        phase_age += 1
        if phase_age >= 6:
            phase_idx = (phase_idx + 1) % len(schedule)
            phase_age = 0
            
        best_idx = np.argmax(scores)
        # CONFORM TO CONTRACT
        report_row = {
            "method": "market_cyclic_replay_v3",
            "seed": args.seed,
            "generation": gen,
            "profit": round(profits[best_idx], 6),
            "drawdown": round(drawdowns[best_idx], 6),
            "sharpe_like": round(sharpes[best_idx], 6),
            "turnover": round(turnovers[best_idx], 6),
            "motif_count": 0,
            "niche_count": 0,
            "score": round(scores[best_idx], 6)
        }
        rows.append(report_row)
        
        total_surv = survival_count / (len(population) * args.eval_seeds)
        print(f"Gen {gen:2} | Phase: {phase:7} | Profit: {report_row['profit']:+.4f} | Surv: {total_surv:.1%} | Score: {report_row['score']:.4f}")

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
    }
    csv_path, _meta_path = write_market_report(report_dir, f"benchmark_v3_seed{args.seed}", rows, metadata)
    
    # Save agent
    checkpoint_dir = Path(__file__).resolve().parents[1] / "outputs" / "checkpoints_v3"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    best_agent = population[np.argmax(scores)]
    checkpoint_path = save_agent_checkpoint(checkpoint_dir, "benchmark_v3_agent.pkl", best_agent)
    print(f"\nBenchmark complete. Report saved to {csv_path}")
    print(f"Agent saved to {checkpoint_path}")

if __name__ == "__main__":
    main()
