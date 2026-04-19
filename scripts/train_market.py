from __future__ import annotations
import sys
from pathlib import Path

# Add src to sys.path
sys.path.append(str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import argparse
from market.env import SinisterMarketEnv
from market.encoders import MarketStateEncoder
from agents import QAgent, Rollout
from evolution import evolve_population
from novelty import NoveltyArchive
from replay import SuccessReplayBank

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--generations", type=int, default=60)
    parser.add_argument("--population", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    
    rng = np.random.default_rng(args.seed)
    env = SinisterMarketEnv(window_size=5, max_steps=150)
    encoder = MarketStateEncoder(window_size=4) # window_size 4 enough for 486 states
    
    population = [QAgent(encoder.n_states, env.n_actions, rng) for _ in range(args.population)]
    # Use larger max_items for better novelty comparison
    archive = NoveltyArchive(size=100, max_items=500)
    replay_bank = SuccessReplayBank(max_items=300)
    
    schedule = ("explore", "operate", "replay")
    phase_idx = 0
    phase_age = 0
    
    print(f"--- Training on THE SINISTER MARKET v2 ---")
    print(f"Algorithm: Trajectory Novelty + Volatility Awareness")
    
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
                        # Direct state-visit bonus to drive coverage
                        reward += 0.04 * archive.position_bonus((next_state % 100, next_state // 100))
                        
                    agent.update(state, action, reward, next_state, done)
                    
                    actions.append(action)
                    rewards.append(reward)
                    states.append(next_state)
                    # For novelty archive, we use a 2D projection of the state
                    positions.append((next_state % 100, next_state // 100))
                    state = next_state
                    if done:
                        rollout = Rollout(states, positions, actions, rewards, info["success"], len(actions), sum(rewards))
                        archive.add(positions, info["success"])
                        if info["success"]:
                            replay_bank.add(rollout)
                        break

        # Robustness Evaluation
        scores = []
        survival_count = 0
        for agent in population:
            eval_profits = []
            survived = 0
            for i in range(12): # More test seeds
                obs = env.reset(seed=8000 + i)
                done = False
                while not done:
                    state = encoder.encode(obs)
                    action = agent.act(state, 0.0)
                    obs, reward, done, info = env.step(action)
                eval_profits.append(info["equity"] - 1.0)
                if info["equity"] > 0.4: # Tighter bust limit
                    survived += 1
            
            # Using Trajectory Novelty as a secondary score component in Explore phase
            avg_profit = sum(eval_profits) / 12
            survival_rate = survived / 12
            
            if phase == "explore":
                # Encourage DIFFERENT behaviors across evaluation seeds
                novelty_score = archive.trajectory_novelty(positions)
                scores.append(avg_profit + 0.1 * survival_rate + 0.05 * novelty_score)
            else:
                scores.append(avg_profit + 0.2 * survival_rate)
            
            survival_count += survived
            
        population = evolve_population(population, scores, rng, elite_frac=0.2, mutation_scale=0.12)
        
        if phase == "replay":
            for agent in population:
                replay_bank.reinforce(agent, rng, passes=4, reward=0.08)
                
        phase_age += 1
        if phase_age >= 6:
            phase_idx = (phase_idx + 1) % len(schedule)
            phase_age = 0
            
        best_profit = max(scores) - 0.1 if phase != "explore" else max(scores) - 0.15
        total_surv = survival_count / (len(population) * 12)
        print(f"Gen {gen:2} | Phase: {phase:7} | Best Profit: {best_profit:+.4f} | Surv: {total_surv:.1%} | Archive: {archive.coverage():.2%}")

    # Save the best agent and population
    output_dir = Path(__file__).resolve().parents[1] / "outputs" / "checkpoints"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Find the absolute best by re-evaluating the top candidates one last time
    def get_agent_score(a):
        total_equity = 0
        for i in range(20):
            obs = env.reset(seed=10000 + i)
            total_equity += _run_eval(env, encoder, a)
        return total_equity

    best_agent = max(population, key=get_agent_score)
    
    import pickle
    with open(output_dir / "best_agent.pkl", "wb") as f:
        pickle.dump(best_agent, f)
    print(f"\nTraining complete. Best agent saved to {output_dir}/best_agent.pkl")

def _run_eval(env, encoder, agent):
    obs = env.reset()
    done = False
    while not done:
        state = encoder.encode(obs)
        action = agent.act(state, 0.0)
        obs, reward, done, info = env.step(action)
    return info["equity"]

if __name__ == "__main__":
    main()
