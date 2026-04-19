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
from novelty import NoveltyArchive
from ecology_v3 import EcologyV3Archive
from ecology import ScoredMotifBank

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--generations", type=int, default=60)
    parser.add_argument("--population", type=int, default=36)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--window-size", type=int, default=10)
    parser.add_argument("--encoder-window-size", type=int, default=6)
    parser.add_argument("--max-steps", type=int, default=200)
    parser.add_argument("--eval-seeds", type=int, default=5)
    args = parser.parse_args()
    
    rng = np.random.default_rng(args.seed)
    env = EldritchMarketEnv(window_size=args.window_size, max_steps=args.max_steps)
    encoder = EldritchStateEncoder(window_size=args.encoder_window_size)
    
    population = [QAgent(encoder.n_states, env.n_actions, rng) for _ in range(args.population)]
    archive = NoveltyArchive(size=150, max_items=500)
    niche_archive = EcologyV3Archive(max_cells=128)
    motif_bank = ScoredMotifBank(max_items=160)
    hall_of_fame = [agent.clone() for agent in population[:6]]
    
    # V3 NO PHASES - Continuous High-Stakes Evolution
    rows = []
    
    print("--- ECOLOGY V3 (SURVIVAL INSTINCT) ---")
    print("Mandate: Pay Rent (Profit) or Face Eviction. Blended Rewards.")
    
    for gen in range(args.generations):
        # 1. Training with 70/30 Instinctive Reward
        for idx, agent in enumerate(population):
            for ep in range(2):
                obs = env.reset(seed=args.seed + gen*1000 + idx*10 + ep)
                state = encoder.encode(obs)
                states, actions, rewards = [state], [], []
                while True:
                    # Constant exploration pressure (no pulses)
                    action = agent.act(state, 0.22)
                    next_obs, reward, done, info = env.step(action)
                    next_state = encoder.encode(next_obs)
                    
                    # CURIOSITY BONUS (40% weight proxy)
                    novelty_bonus = 0.06 * archive.position_bonus((next_state % 50, next_state // 50))
                    
                    # REWARD FUSION: Reward is 0.7*P + 0.3*N
                    fusion_reward = 0.7 * reward + 0.3 * novelty_bonus
                    
                    agent.update(state, action, fusion_reward, next_state, done)
                    actions.append(action)
                    rewards.append(reward)
                    states.append(next_state)
                    state = next_state
                    if done:
                        r = Rollout(states, [], actions, rewards, info["success"], len(actions), info["equity"]-1.0)
                        archive.add([(s % 50, s // 50) for s in states], info["success"])
                        
                        novelty = archive.trajectory_novelty([(s % 50, s // 50) for s in states])
                        niche_archive.add(agent, r, info["equity"]-1.0, novelty, info["regime"], 200)
                        if info["equity"] > 1.02:
                            motif_bank.add_rollout(r, 200)
                        break

        # 2. Evaluation
        scores = []
        profits, drawdowns, sharpes, turnovers = [], [], [], []
        for agent in population:
            eval_e = []
            eval_drawdowns, eval_sharpes, eval_turnovers = [], [], []
            for i in range(args.eval_seeds):
                obs = env.reset(seed=9000 + i)
                done = False
                equities = [1.0]
                pos_changes = 0
                last_pos = 0
                while not done:
                    action = agent.act(encoder.encode(obs), 0.0)
                    if action != last_pos:
                        pos_changes += 1
                    last_pos = action
                    obs, reward, done, info = env.step(action)
                    equities.append(info["equity"])
                eval_e.append(info["equity"])
                peaks = np.maximum.accumulate(equities)
                eval_drawdowns.append(np.max((peaks - equities) / peaks))
                rets = np.diff(equities) / equities[:-1]
                eval_sharpes.append(np.mean(rets) / np.std(rets) if np.std(rets) > 0 else 0)
                eval_turnovers.append(pos_changes / len(equities))
            avg_p = np.mean(eval_e) - 1.0
            scores.append(avg_p)
            profits.append(avg_p)
            drawdowns.append(np.mean(eval_drawdowns))
            sharpes.append(np.mean(eval_sharpes))
            turnovers.append(np.mean(eval_turnovers))
            
        # 3. Instinctive Evolution
        # Sample based on 'Merchant' bias (profitable agents)
        population = niche_archive.sample_instinctive(rng, args.population)
        # Apply slight mutation to children
        for a in population:
            a.mutate(scale=0.06, rate=0.07)
        
        # Keep Top 3 Hall of Famers
        hof_order = np.argsort(profits)[::-1]
        population[:3] = [hall_of_fame[i].clone() for i in range(3)]
        hall_of_fame = [population[i].clone() for i in hof_order[:6]]
        
        # Periodic Motif Bombardment
        if gen % 3 == 0:
            for agent in population:
                motif_bank.reinforce(agent, rng, passes=5, reward=0.12)
                
        best_p = max(profits)
        best_idx = int(np.argmax(profits))
        merchants = sum(1 for cell in niche_archive.cells.values() for e in cell if e.is_merchant)
        report_row = {
            "method": "market_ecology_v3_instinct",
            "seed": args.seed,
            "generation": gen,
            "profit": round(profits[best_idx], 6),
            "drawdown": round(drawdowns[best_idx], 6),
            "sharpe_like": round(sharpes[best_idx], 6),
            "turnover": round(turnovers[best_idx], 6),
            "motif_count": len(motif_bank),
            "niche_count": len(niche_archive),
            "score": round(scores[best_idx], 6),
        }
        rows.append(report_row)
        print(f"Gen {gen:2} | Profit: {best_p:+.4f} | Niches: {len(niche_archive):3} | Merchants: {merchants:3}")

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
    csv_path, _meta_path = write_market_report(report_dir, f"ecology_v3_main_seed{args.seed}", rows, metadata)
    checkpoint_dir = Path(__file__).resolve().parents[1] / "outputs" / "checkpoints_ecology_v3"
    checkpoint_path = save_agent_checkpoint(checkpoint_dir, "best_ecology_v3_main_agent.pkl", population[np.argmax(scores)])
    print(f"V3 instinct training complete. Best profit achieved: {best_p:+.4f}")
    print(f"Report saved to {csv_path}")
    print(f"Agent saved to {checkpoint_path}")

if __name__ == "__main__":
    main()
