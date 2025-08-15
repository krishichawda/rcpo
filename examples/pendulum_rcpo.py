#!/usr/bin/env python3
"""
Example script for running RCPO on Pendulum environment.

This script demonstrates how to use the RCPO implementation
to train a constrained policy on the Pendulum environment.
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import gymnasium as gym
import numpy as np
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from stable_baselines3.common.monitor import Monitor

from rcpo import RCPO
from rcpo.envs import ConstraintWrapper, PendulumCostFunction
from rcpo.utils import setup_wandb, plot_constraint_violations, create_summary_report


def main():
    """Run RCPO experiment on Pendulum."""
    print("Starting RCPO Pendulum Experiment")
    print("=" * 50)
    
    # Environment setup
    env_name = "Pendulum-v1"
    
    # Create base environment
    env = gym.make(env_name)
    env = Monitor(env)
    
    # Create cost function for Pendulum
    cost_function = PendulumCostFunction(
        energy_threshold=0.8  # Energy threshold for safety
    )
    
    # Create constraint wrapper
    env = ConstraintWrapper(
        env=env,
        cost_function=cost_function,
        cost_threshold=0.5,  # Maximum allowed cost
        gamma=0.99,
        track_constraints=True
    )
    
    # Vectorize environment
    env = DummyVecEnv([lambda: env])
    
    # Add normalization for continuous control
    env = VecNormalize(env, norm_obs=True, norm_reward=True)
    
    # RCPO configuration
    config = {
        "policy": "MlpPolicy",
        "learning_rate": 3e-4,
        "n_steps": 2048,
        "batch_size": 64,
        "n_epochs": 10,
        "gamma": 0.99,
        "gae_lambda": 0.95,
        "clip_range": 0.2,
        "ent_coef": 0.01,  # Slight entropy for exploration
        "vf_coef": 0.5,
        "max_grad_norm": 0.5,
        "cost_threshold": 0.5,
        "lambda_lr": 5e-4,
        "lambda_init": 0.5,
        "lambda_max": 100.0,
        "constraint_weight": 1.0,
        "use_wandb": True,
        "wandb_project": "rcpo-pendulum",
        "wandb_run_name": "pendulum_rcpo_demo",
        "verbose": 1,
        "seed": 42,
        "device": "auto",
        "tensorboard_log": "./logs/pendulum/"
    }
    
    # Initialize W&B
    if config["use_wandb"]:
        wandb_run = setup_wandb(
            project_name=config["wandb_project"],
            run_name=config["wandb_run_name"],
            config=config,
            tags=["pendulum", "rcpo", "demo"]
        )
    
    # Create RCPO model
    print("Creating RCPO model...")
    model = RCPO(
        policy=config["policy"],
        env=env,
        learning_rate=config["learning_rate"],
        n_steps=config["n_steps"],
        batch_size=config["batch_size"],
        n_epochs=config["n_epochs"],
        gamma=config["gamma"],
        gae_lambda=config["gae_lambda"],
        clip_range=config["clip_range"],
        ent_coef=config["ent_coef"],
        vf_coef=config["vf_coef"],
        max_grad_norm=config["max_grad_norm"],
        cost_threshold=config["cost_threshold"],
        lambda_lr=config["lambda_lr"],
        lambda_init=config["lambda_init"],
        lambda_max=config["lambda_max"],
        constraint_weight=config["constraint_weight"],
        use_wandb=config["use_wandb"],
        wandb_project=config["wandb_project"],
        wandb_run_name=config["wandb_run_name"],
        verbose=config["verbose"],
        seed=config["seed"],
        device=config["device"],
        tensorboard_log=config["tensorboard_log"]
    )
    
    # Training parameters
    total_timesteps = 200000
    eval_freq = 20000
    n_eval_episodes = 5
    
    print(f"Training for {total_timesteps} timesteps...")
    
    # Train the model
    model.learn(
        total_timesteps=total_timesteps,
        log_interval=1,
        eval_freq=eval_freq,
        n_eval_episodes=n_eval_episodes,
        tb_log_name="RCPO_Pendulum"
    )
    
    # Get constraint statistics
    constraint_stats = model.get_constraint_stats()
    
    # Evaluate final performance
    print("\nEvaluating final performance...")
    final_rewards = []
    final_costs = []
    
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
        
        final_rewards.append(episode_reward)
        final_costs.append(episode_cost)
    
    # Print results
    print(f"\nFinal Results:")
    print(f"Average Reward: {np.mean(final_rewards):.2f} ± {np.std(final_rewards):.2f}")
    print(f"Average Cost: {np.mean(final_costs):.4f} ± {np.std(final_costs):.4f}")
    print(f"Cost Threshold: {config['cost_threshold']}")
    print(f"Constraint Satisfied: {np.mean(final_costs) <= config['cost_threshold']}")
    
    # Create plots
    print("\nCreating plots...")
    plot_constraint_violations(
        constraint_violations=constraint_stats.get('constraint_violations', []),
        lambda_history=constraint_stats.get('lambda_history', []),
        episode_costs=constraint_stats.get('episode_costs', []),
        cost_threshold=config['cost_threshold'],
        save_path="./plots/pendulum_constraint_violations.png",
        show_plot=False
    )
    
    # Create summary report
    results = {
        "final_reward": np.mean(final_rewards),
        "final_cost": np.mean(final_costs),
        "constraint_stats": constraint_stats,
        "config": config
    }
    
    report = create_summary_report(results, config)
    print("\n" + report)
    
    # Save model and normalization
    model.save("./models/pendulum_rcpo_final")
    env.save("./models/pendulum_vec_normalize.pkl")
    print("\nModel and normalization saved to ./models/")
    
    # Close W&B
    if config["use_wandb"]:
        import wandb
        wandb.finish()
    
    print("\nExperiment completed successfully!")


if __name__ == "__main__":
    main()
