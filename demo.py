#!/usr/bin/env python3
"""
Demo script for RCPO (Reward Constrained Policy Optimization).

This script demonstrates the basic usage of RCPO for safe reinforcement learning.
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import gymnasium as gym
import numpy as np
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.monitor import Monitor

from rcpo import RCPO
from rcpo.envs import ConstraintWrapper, DefaultCostFunction
from rcpo.utils import plot_constraint_violations


def main():
    """Run a simple RCPO demo."""
    print("RCPO Demo: Safe Reinforcement Learning")
    print("=" * 50)
    
    # Create environment
    print("1. Creating CartPole environment with constraints...")
    env = gym.make("CartPole-v1")
    env = Monitor(env)
    
    # Add constraint wrapper
    env = ConstraintWrapper(
        env=env,
        cost_function=DefaultCostFunction(cost_type="action_magnitude"),
        cost_threshold=0.05,  # Low cost threshold for safety
        gamma=0.99,
        track_constraints=True
    )
    
    # Vectorize for stable-baselines3
    env = DummyVecEnv([lambda: env])
    
    # Create RCPO model
    print("2. Creating RCPO model...")
    model = RCPO(
        policy="MlpPolicy",
        env=env,
        learning_rate=3e-4,
        n_steps=1024,
        batch_size=64,
        n_epochs=4,
        gamma=0.99,
        cost_threshold=0.05,
        lambda_lr=1e-3,
        lambda_init=1.0,
        lambda_max=50.0,
        use_wandb=False,  # Disable W&B for demo
        verbose=1
    )
    
    # Train the model
    print("3. Training RCPO model...")
    print("   This will take a few minutes...")
    
    model.learn(
        total_timesteps=50000,
        log_interval=1
    )
    
    # Evaluate the trained model
    print("4. Evaluating trained model...")
    rewards = []
    costs = []
    
    for episode in range(10):
        obs = env.reset()
        episode_reward = 0
        episode_cost = 0
        done = False
        
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, done, info = env.step(action)
            episode_reward += reward[0]
            
            if isinstance(info, list) and len(info) > 0:
                episode_cost += info[0].get('cost', 0)
        
        rewards.append(episode_reward)
        costs.append(episode_cost)
    
    # Print results
    print("\nResults:")
    print(f"Average Reward: {np.mean(rewards):.2f} ± {np.std(rewards):.2f}")
    print(f"Average Cost: {np.mean(costs):.4f} ± {np.std(costs):.4f}")
    print(f"Cost Threshold: 0.05")
    print(f"Constraint Satisfied: {np.mean(costs) <= 0.05}")
    
    # Get constraint statistics
    constraint_stats = model.get_constraint_stats()
    
    # Create visualization
    print("5. Creating constraint violation plot...")
    plot_constraint_violations(
        constraint_violations=constraint_stats.get('constraint_violations', []),
        lambda_history=constraint_stats.get('lambda_history', []),
        episode_costs=constraint_stats.get('episode_costs', []),
        cost_threshold=0.05,
        save_path="./demo_constraint_plot.png",
        show_plot=True
    )
    
    # Save the model
    print("6. Saving trained model...")
    model.save("./demo_rcpo_model")
    
    print("\nDemo completed successfully!")
    print("Key takeaways:")
    print("- RCPO learns to balance reward maximization with constraint satisfaction")
    print("- The Lagrangian multiplier (lambda) adapts to enforce constraints")
    print("- The policy learns to avoid high-cost actions while maintaining performance")
    print("- Check 'demo_constraint_plot.png' for visualization of constraint violations")


if __name__ == "__main__":
    main()
