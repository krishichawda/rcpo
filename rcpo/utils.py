"""
Utility functions for RCPO implementation.

This module provides helper functions for Weights & Biases integration,
plotting, and other utilities needed for RCPO experiments.
"""

import wandb
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from typing import Dict, List, Optional, Any, Tuple
import os
import json
import time


def setup_wandb(
    project_name: str = "rcpo",
    run_name: Optional[str] = None,
    config: Optional[Dict[str, Any]] = None,
    tags: Optional[List[str]] = None,
    notes: Optional[str] = None,
    resume: bool = False
) -> wandb.run:
    """
    Set up Weights & Biases logging for RCPO experiments.
    
    Args:
        project_name: Name of the W&B project
        run_name: Name of the current run
        config: Configuration dictionary to log
        tags: List of tags for the run
        notes: Notes about the experiment
        resume: Whether to resume a previous run
        
    Returns:
        W&B run object
    """
    if run_name is None:
        run_name = f"rcpo_{int(time.time())}"
    
    if config is None:
        config = {}
    
    if tags is None:
        tags = ["rcpo", "constrained-rl"]
    
    # Initialize W&B run
    run = wandb.init(
        project=project_name,
        name=run_name,
        config=config,
        tags=tags,
        notes=notes,
        resume=resume
    )
    
    return run


def plot_constraint_violations(
    constraint_violations: List[float],
    lambda_history: List[float],
    episode_costs: List[float],
    cost_threshold: float,
    save_path: Optional[str] = None,
    show_plot: bool = True
) -> None:
    """
    Plot constraint violation statistics.
    
    Args:
        constraint_violations: List of constraint violation rates
        lambda_history: List of lambda parameter values
        episode_costs: List of episode costs
        cost_threshold: Cost threshold for constraints
        save_path: Path to save the plot
        show_plot: Whether to display the plot
    """
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    # Plot 1: Constraint violations over time
    axes[0, 0].plot(constraint_violations, label='Violation Rate', color='red')
    axes[0, 0].axhline(y=0, color='black', linestyle='--', alpha=0.5)
    axes[0, 0].set_title('Constraint Violations Over Time')
    axes[0, 0].set_xlabel('Update Step')
    axes[0, 0].set_ylabel('Violation Rate')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # Plot 2: Lambda parameter evolution
    axes[0, 1].plot(lambda_history, label='Lambda', color='blue')
    axes[0, 1].set_title('Lagrangian Multiplier Evolution')
    axes[0, 1].set_xlabel('Update Step')
    axes[0, 1].set_ylabel('Lambda Value')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    # Plot 3: Episode costs vs threshold
    axes[1, 0].plot(episode_costs, label='Episode Cost', color='green')
    axes[1, 0].axhline(y=cost_threshold, color='red', linestyle='--', label=f'Threshold ({cost_threshold})')
    axes[1, 0].set_title('Episode Costs vs Threshold')
    axes[1, 0].set_xlabel('Episode')
    axes[1, 0].set_ylabel('Cost')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)
    
    # Plot 4: Cost distribution
    if episode_costs:
        axes[1, 1].hist(episode_costs, bins=30, alpha=0.7, color='green', edgecolor='black')
        axes[1, 1].axvline(x=cost_threshold, color='red', linestyle='--', label=f'Threshold ({cost_threshold})')
        axes[1, 1].set_title('Cost Distribution')
        axes[1, 1].set_xlabel('Cost')
        axes[1, 1].set_ylabel('Frequency')
        axes[1, 1].legend()
        axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    if show_plot:
        plt.show()
    else:
        plt.close()


def plot_training_curves(
    rewards: List[float],
    costs: List[float],
    constraint_losses: List[float],
    save_path: Optional[str] = None,
    show_plot: bool = True
) -> None:
    """
    Plot training curves for rewards, costs, and constraint losses.
    
    Args:
        rewards: List of episode rewards
        costs: List of episode costs
        constraint_losses: List of constraint losses
        save_path: Path to save the plot
        show_plot: Whether to display the plot
    """
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    # Plot rewards
    axes[0].plot(rewards, color='blue')
    axes[0].set_title('Episode Rewards')
    axes[0].set_xlabel('Episode')
    axes[0].set_ylabel('Reward')
    axes[0].grid(True, alpha=0.3)
    
    # Plot costs
    axes[1].plot(costs, color='red')
    axes[1].set_title('Episode Costs')
    axes[1].set_xlabel('Episode')
    axes[1].set_ylabel('Cost')
    axes[1].grid(True, alpha=0.3)
    
    # Plot constraint losses
    axes[2].plot(constraint_losses, color='orange')
    axes[2].set_title('Constraint Losses')
    axes[2].set_xlabel('Update Step')
    axes[2].set_ylabel('Loss')
    axes[2].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    if show_plot:
        plt.show()
    else:
        plt.close()


def log_constraint_stats_to_wandb(
    constraint_stats: Dict[str, Any],
    step: int,
    prefix: str = "constraint"
) -> None:
    """
    Log constraint statistics to Weights & Biases.
    
    Args:
        constraint_stats: Dictionary containing constraint statistics
        step: Current training step
        prefix: Prefix for metric names
    """
    if not wandb.run:
        return
    
    metrics = {}
    
    # Extract key metrics
    if 'violation_rate' in constraint_stats:
        metrics[f"{prefix}/violation_rate"] = constraint_stats['violation_rate']
    
    if 'avg_cost' in constraint_stats:
        metrics[f"{prefix}/avg_cost"] = constraint_stats['avg_cost']
    
    if 'total_cost' in constraint_stats:
        metrics[f"{prefix}/total_cost"] = constraint_stats['total_cost']
    
    if 'discounted_cost' in constraint_stats:
        metrics[f"{prefix}/discounted_cost"] = constraint_stats['discounted_cost']
    
    if 'cost_threshold' in constraint_stats:
        metrics[f"{prefix}/cost_threshold"] = constraint_stats['cost_threshold']
    
    if 'constraint_satisfied' in constraint_stats:
        metrics[f"{prefix}/constraint_satisfied"] = int(constraint_stats['constraint_satisfied'])
    
    # Log metrics
    wandb.log(metrics, step=step)


def create_experiment_config(
    env_name: str,
    cost_threshold: float,
    lambda_lr: float,
    lambda_init: float,
    learning_rate: float = 3e-4,
    n_steps: int = 2048,
    batch_size: int = 64,
    n_epochs: int = 10,
    gamma: float = 0.99,
    **kwargs
) -> Dict[str, Any]:
    """
    Create a standardized experiment configuration.
    
    Args:
        env_name: Name of the environment
        cost_threshold: Cost threshold for constraints
        lambda_lr: Learning rate for Lagrangian multiplier
        lambda_init: Initial value for Lagrangian multiplier
        learning_rate: Policy learning rate
        n_steps: Number of steps per update
        batch_size: Batch size for training
        n_epochs: Number of epochs per update
        gamma: Discount factor
        **kwargs: Additional configuration parameters
        
    Returns:
        Configuration dictionary
    """
    config = {
        "env_name": env_name,
        "algorithm": "RCPO",
        "cost_threshold": cost_threshold,
        "lambda_lr": lambda_lr,
        "lambda_init": lambda_init,
        "learning_rate": learning_rate,
        "n_steps": n_steps,
        "batch_size": batch_size,
        "n_epochs": n_epochs,
        "gamma": gamma,
        "gae_lambda": 0.95,
        "clip_range": 0.2,
        "ent_coef": 0.0,
        "vf_coef": 0.5,
        "max_grad_norm": 0.5,
        "use_wandb": True,
        "wandb_project": "rcpo",
        "tensorboard_log": "./logs/",
        "verbose": 1,
        "seed": 42,
        "device": "auto",
    }
    
    # Update with any additional parameters
    config.update(kwargs)
    
    return config


def save_experiment_results(
    results: Dict[str, Any],
    config: Dict[str, Any],
    save_dir: str = "./results"
) -> str:
    """
    Save experiment results and configuration.
    
    Args:
        results: Dictionary containing experiment results
        config: Experiment configuration
        save_dir: Directory to save results
        
    Returns:
        Path to saved results
    """
    # Create save directory
    os.makedirs(save_dir, exist_ok=True)
    
    # Generate timestamp
    timestamp = int(time.time())
    
    # Create results directory
    results_dir = os.path.join(save_dir, f"rcpo_experiment_{timestamp}")
    os.makedirs(results_dir, exist_ok=True)
    
    # Save configuration
    config_path = os.path.join(results_dir, "config.json")
    with open(config_path, 'w') as f:
        json.dump(config, f, indent=2)
    
    # Save results
    results_path = os.path.join(results_dir, "results.json")
    with open(results_path, 'w') as f:
        # Convert numpy arrays to lists for JSON serialization
        serializable_results = {}
        for key, value in results.items():
            if isinstance(value, np.ndarray):
                serializable_results[key] = value.tolist()
            elif isinstance(value, (list, tuple)) and len(value) > 0 and isinstance(value[0], np.ndarray):
                serializable_results[key] = [v.tolist() if isinstance(v, np.ndarray) else v for v in value]
            else:
                serializable_results[key] = value
        
        json.dump(serializable_results, f, indent=2)
    
    print(f"Experiment results saved to: {results_dir}")
    return results_dir


def load_experiment_results(results_dir: str) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """
    Load experiment results and configuration.
    
    Args:
        results_dir: Directory containing experiment results
        
    Returns:
        Tuple of (results, config)
    """
    # Load configuration
    config_path = os.path.join(results_dir, "config.json")
    with open(config_path, 'r') as f:
        config = json.load(f)
    
    # Load results
    results_path = os.path.join(results_dir, "results.json")
    with open(results_path, 'r') as f:
        results = json.load(f)
    
    return results, config


def compute_constraint_metrics(
    episode_costs: List[float],
    cost_threshold: float,
    window_size: int = 100
) -> Dict[str, float]:
    """
    Compute comprehensive constraint satisfaction metrics.
    
    Args:
        episode_costs: List of episode costs
        cost_threshold: Cost threshold
        window_size: Window size for rolling statistics
        
    Returns:
        Dictionary of constraint metrics
    """
    if not episode_costs:
        return {}
    
    costs = np.array(episode_costs)
    
    # Basic statistics
    avg_cost = np.mean(costs)
    std_cost = np.std(costs)
    max_cost = np.max(costs)
    min_cost = np.min(costs)
    
    # Constraint violation statistics
    violations = costs > cost_threshold
    violation_rate = np.mean(violations)
    violation_count = np.sum(violations)
    
    # Rolling statistics
    if len(costs) >= window_size:
        rolling_avg = np.mean(costs[-window_size:])
        rolling_violation_rate = np.mean(violations[-window_size:])
    else:
        rolling_avg = avg_cost
        rolling_violation_rate = violation_rate
    
    # Safety margin
    safety_margin = cost_threshold - avg_cost
    
    return {
        'avg_cost': avg_cost,
        'std_cost': std_cost,
        'max_cost': max_cost,
        'min_cost': min_cost,
        'violation_rate': violation_rate,
        'violation_count': violation_count,
        'rolling_avg_cost': rolling_avg,
        'rolling_violation_rate': rolling_violation_rate,
        'safety_margin': safety_margin,
        'constraint_satisfied': safety_margin >= 0,
        'total_episodes': len(costs)
    }


def create_summary_report(
    results: Dict[str, Any],
    config: Dict[str, Any],
    save_path: Optional[str] = None
) -> str:
    """
    Create a summary report of the experiment.
    
    Args:
        results: Experiment results
        config: Experiment configuration
        save_path: Path to save the report
        
    Returns:
        Report text
    """
    report_lines = []
    report_lines.append("=" * 60)
    report_lines.append("RCPO EXPERIMENT SUMMARY REPORT")
    report_lines.append("=" * 60)
    report_lines.append("")
    
    # Configuration summary
    report_lines.append("CONFIGURATION:")
    report_lines.append("-" * 20)
    for key, value in config.items():
        report_lines.append(f"{key}: {value}")
    report_lines.append("")
    
    # Results summary
    report_lines.append("RESULTS:")
    report_lines.append("-" * 20)
    
    if 'constraint_stats' in results:
        stats = results['constraint_stats']
        report_lines.append(f"Final Average Cost: {stats.get('avg_cost', 'N/A'):.4f}")
        report_lines.append(f"Cost Threshold: {stats.get('cost_threshold', 'N/A'):.4f}")
        report_lines.append(f"Violation Rate: {stats.get('violation_rate', 'N/A'):.4f}")
        report_lines.append(f"Constraint Satisfied: {stats.get('constraint_satisfied', 'N/A')}")
        report_lines.append(f"Safety Margin: {stats.get('safety_margin', 'N/A'):.4f}")
    
    if 'final_reward' in results:
        report_lines.append(f"Final Average Reward: {results['final_reward']:.4f}")
    
    if 'training_time' in results:
        report_lines.append(f"Training Time: {results['training_time']:.2f} seconds")
    
    report_lines.append("")
    report_lines.append("=" * 60)
    
    report_text = "\n".join(report_lines)
    
    if save_path:
        with open(save_path, 'w') as f:
            f.write(report_text)
    
    return report_text
