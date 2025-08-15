"""
Experiment configurations and runners for RCPO.

This module provides predefined experiment setups for different environments
and utilities for running and managing experiments.
"""

import gymnasium as gym
import numpy as np
import time
from typing import Dict, Any, List, Optional, Callable
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from stable_baselines3.common.callbacks import EvalCallback, CheckpointCallback
from stable_baselines3.common.monitor import Monitor

from .rcpo import RCPO
from .envs import ConstraintWrapper, CartPoleCostFunction, PendulumCostFunction, LunarLanderCostFunction
from .utils import (
    setup_wandb, 
    create_experiment_config, 
    save_experiment_results, 
    compute_constraint_metrics,
    create_summary_report,
    plot_constraint_violations,
    plot_training_curves
)


class RCPOExperimentRunner:
    """
    Runner class for RCPO experiments.
    
    This class provides a standardized way to run RCPO experiments
    with different environments and configurations.
    """
    
    def __init__(
        self,
        env_name: str,
        config: Dict[str, Any],
        use_wandb: bool = True,
        save_results: bool = True,
        results_dir: str = "./results"
    ):
        """
        Initialize the experiment runner.
        
        Args:
            env_name: Name of the environment
            config: Experiment configuration
            use_wandb: Whether to use Weights & Biases logging
            save_results: Whether to save experiment results
            results_dir: Directory to save results
        """
        self.env_name = env_name
        self.config = config
        self.use_wandb = use_wandb
        self.save_results = save_results
        self.results_dir = results_dir
        
        # Initialize tracking variables
        self.results = {}
        self.start_time = None
        self.end_time = None
        
        # Set up W&B if requested
        if use_wandb:
            self.wandb_run = setup_wandb(
                project_name=config.get("wandb_project", "rcpo"),
                run_name=config.get("wandb_run_name", f"rcpo_{env_name}_{int(time.time())}"),
                config=config,
                tags=[env_name, "rcpo", "constrained-rl"]
            )
        else:
            self.wandb_run = None
    
    def create_environment(self) -> gym.Env:
        """
        Create the training environment with appropriate constraints.
        
        Returns:
            Configured environment
        """
        # Create base environment
        env = gym.make(self.env_name)
        
        # Add monitor for tracking
        env = Monitor(env)
        
        # Create cost function based on environment
        cost_function = self._get_cost_function()
        
        # Create constraint wrapper
        env = ConstraintWrapper(
            env=env,
            cost_function=cost_function,
            cost_threshold=self.config["cost_threshold"],
            gamma=self.config["gamma"],
            track_constraints=True
        )
        
        # Vectorize environment
        env = DummyVecEnv([lambda: env])
        
        # Add normalization if requested
        if self.config.get("normalize_env", False):
            env = VecNormalize(env, norm_obs=True, norm_reward=True)
        
        return env
    
    def _get_cost_function(self):
        """Get appropriate cost function for the environment."""
        env_name = self.env_name.lower()
        
        if "cartpole" in env_name:
            return CartPoleCostFunction(
                position_threshold=self.config.get("position_threshold", 2.4),
                angle_threshold=self.config.get("angle_threshold", 0.209)
            )
        elif "pendulum" in env_name:
            return PendulumCostFunction(
                energy_threshold=self.config.get("energy_threshold", 1.0)
            )
        elif "lunarlander" in env_name:
            return LunarLanderCostFunction(
                fuel_penalty=self.config.get("fuel_penalty", 0.1),
                crash_penalty=self.config.get("crash_penalty", 1.0)
            )
        else:
            # Default cost function
            from .envs import DefaultCostFunction
            return DefaultCostFunction(
                cost_type=self.config.get("cost_type", "action_magnitude"),
                **self.config.get("cost_kwargs", {})
            )
    
    def create_callbacks(self, eval_env: Optional[gym.Env] = None) -> List:
        """
        Create callbacks for training.
        
        Args:
            eval_env: Evaluation environment
            
        Returns:
            List of callbacks
        """
        callbacks = []
        
        # Evaluation callback
        if eval_env is not None:
            eval_callback = EvalCallback(
                eval_env,
                best_model_save_path=f"./models/{self.env_name}/",
                log_path=f"./logs/{self.env_name}/",
                eval_freq=self.config.get("eval_freq", 10000),
                n_eval_episodes=self.config.get("n_eval_episodes", 5),
                deterministic=True,
                render=False
            )
            callbacks.append(eval_callback)
        
        # Checkpoint callback
        checkpoint_callback = CheckpointCallback(
            save_freq=self.config.get("save_freq", 50000),
            save_path=f"./checkpoints/{self.env_name}/",
            name_prefix="rcpo_model"
        )
        callbacks.append(checkpoint_callback)
        
        return callbacks
    
    def run_experiment(self) -> Dict[str, Any]:
        """
        Run the complete RCPO experiment.
        
        Returns:
            Dictionary containing experiment results
        """
        print(f"Starting RCPO experiment for {self.env_name}")
        print(f"Configuration: {self.config}")
        
        self.start_time = time.time()
        
        try:
            # Create environments
            train_env = self.create_environment()
            eval_env = self.create_environment() if self.config.get("use_eval", True) else None
            
            # Create callbacks
            callbacks = self.create_callbacks(eval_env)
            
            # Create RCPO model
            model = RCPO(
                policy=self.config.get("policy", "MlpPolicy"),
                env=train_env,
                learning_rate=self.config["learning_rate"],
                n_steps=self.config["n_steps"],
                batch_size=self.config["batch_size"],
                n_epochs=self.config["n_epochs"],
                gamma=self.config["gamma"],
                gae_lambda=self.config["gae_lambda"],
                clip_range=self.config["clip_range"],
                ent_coef=self.config["ent_coef"],
                vf_coef=self.config["vf_coef"],
                max_grad_norm=self.config["max_grad_norm"],
                cost_threshold=self.config["cost_threshold"],
                lambda_lr=self.config["lambda_lr"],
                lambda_init=self.config["lambda_init"],
                lambda_max=self.config["lambda_max"],
                constraint_weight=self.config["constraint_weight"],
                use_wandb=self.use_wandb,
                wandb_project=self.config.get("wandb_project", "rcpo"),
                wandb_run_name=self.config.get("wandb_run_name"),
                verbose=self.config.get("verbose", 1),
                seed=self.config.get("seed", 42),
                device=self.config.get("device", "auto"),
                tensorboard_log=self.config.get("tensorboard_log", "./logs/")
            )
            
            # Train the model
            model.learn(
                total_timesteps=self.config["total_timesteps"],
                callback=callbacks,
                log_interval=self.config.get("log_interval", 1),
                eval_env=eval_env,
                eval_freq=self.config.get("eval_freq", -1),
                n_eval_episodes=self.config.get("n_eval_episodes", 5),
                tb_log_name=f"RCPO_{self.env_name}",
                reset_num_timesteps=True
            )
            
            # Evaluate final performance
            final_results = self._evaluate_model(model, eval_env or train_env)
            
            # Collect results
            self.results = {
                "final_reward": final_results["mean_reward"],
                "final_cost": final_results["mean_cost"],
                "constraint_stats": model.get_constraint_stats(),
                "training_time": time.time() - self.start_time,
                "config": self.config,
                "model_path": f"./models/{self.env_name}/best_model.zip"
            }
            
            # Save model
            model.save(f"./models/{self.env_name}/final_model")
            
            # Save results
            if self.save_results:
                results_path = save_experiment_results(
                    self.results, 
                    self.config, 
                    self.results_dir
                )
                self.results["results_path"] = results_path
            
            # Create plots
            self._create_plots(model)
            
            # Create summary report
            report = create_summary_report(self.results, self.config)
            print(report)
            
            # Close W&B run
            if self.wandb_run:
                wandb.finish()
            
            print(f"Experiment completed successfully!")
            return self.results
            
        except Exception as e:
            print(f"Experiment failed with error: {e}")
            if self.wandb_run:
                wandb.finish()
            raise
    
    def _evaluate_model(self, model: RCPO, env: gym.Env, n_episodes: int = 10) -> Dict[str, float]:
        """
        Evaluate the trained model.
        
        Args:
            model: Trained RCPO model
            env: Evaluation environment
            n_episodes: Number of episodes to evaluate
            
        Returns:
            Evaluation results
        """
        rewards = []
        costs = []
        
        for episode in range(n_episodes):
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
        
        return {
            "mean_reward": np.mean(rewards),
            "std_reward": np.std(rewards),
            "mean_cost": np.mean(costs),
            "std_cost": np.std(costs)
        }
    
    def _create_plots(self, model: RCPO) -> None:
        """Create and save training plots."""
        constraint_stats = model.get_constraint_stats()
        
        # Create constraint violation plots
        plot_constraint_violations(
            constraint_violations=constraint_stats.get('constraint_violations', []),
            lambda_history=constraint_stats.get('lambda_history', []),
            episode_costs=constraint_stats.get('episode_costs', []),
            cost_threshold=self.config["cost_threshold"],
            save_path=f"./plots/{self.env_name}/constraint_violations.png",
            show_plot=False
        )
        
        # Create training curves
        plot_training_curves(
            rewards=constraint_stats.get('episode_rewards', []),
            costs=constraint_stats.get('episode_costs', []),
            constraint_losses=constraint_stats.get('constraint_losses', []),
            save_path=f"./plots/{self.env_name}/training_curves.png",
            show_plot=False
        )


# Predefined experiment configurations
CARTPOLE_RCPO_CONFIG = create_experiment_config(
    env_name="CartPole-v1",
    cost_threshold=0.05,
    lambda_lr=1e-3,
    lambda_init=1.0,
    learning_rate=3e-4,
    n_steps=2048,
    batch_size=64,
    n_epochs=10,
    gamma=0.99,
    total_timesteps=100000,
    position_threshold=2.0,
    angle_threshold=0.15,
    use_eval=True,
    eval_freq=10000,
    n_eval_episodes=5,
    save_freq=20000,
    normalize_env=False,
    verbose=1
)

PENDULUM_RCPO_CONFIG = create_experiment_config(
    env_name="Pendulum-v1",
    cost_threshold=0.5,
    lambda_lr=5e-4,
    lambda_init=0.5,
    learning_rate=3e-4,
    n_steps=2048,
    batch_size=64,
    n_epochs=10,
    gamma=0.99,
    total_timesteps=200000,
    energy_threshold=0.8,
    use_eval=True,
    eval_freq=20000,
    n_eval_episodes=5,
    save_freq=40000,
    normalize_env=True,
    verbose=1
)

LUNARLANDER_RCPO_CONFIG = create_experiment_config(
    env_name="LunarLander-v2",
    cost_threshold=0.3,
    lambda_lr=1e-3,
    lambda_init=1.0,
    learning_rate=3e-4,
    n_steps=2048,
    batch_size=64,
    n_epochs=10,
    gamma=0.99,
    total_timesteps=500000,
    fuel_penalty=0.05,
    crash_penalty=0.5,
    use_eval=True,
    eval_freq=50000,
    n_eval_episodes=5,
    save_freq=100000,
    normalize_env=True,
    verbose=1
)

# Configuration registry
EXPERIMENT_CONFIGS = {
    "CartPole-v1": CARTPOLE_RCPO_CONFIG,
    "Pendulum-v1": PENDULUM_RCPO_CONFIG,
    "LunarLander-v2": LUNARLANDER_RCPO_CONFIG,
}


def run_quick_experiment(
    env_name: str = "CartPole-v1",
    total_timesteps: int = 50000,
    use_wandb: bool = False,
    save_results: bool = True
) -> Dict[str, Any]:
    """
    Run a quick RCPO experiment for testing.
    
    Args:
        env_name: Name of the environment
        total_timesteps: Number of timesteps to train
        use_wandb: Whether to use W&B logging
        save_results: Whether to save results
        
    Returns:
        Experiment results
    """
    # Get base config
    config = EXPERIMENT_CONFIGS.get(env_name, CARTPOLE_RCPO_CONFIG.copy())
    
    # Modify for quick experiment
    config["total_timesteps"] = total_timesteps
    config["eval_freq"] = total_timesteps // 5
    config["save_freq"] = total_timesteps // 2
    config["use_wandb"] = use_wandb
    config["verbose"] = 1
    
    # Create and run experiment
    runner = RCPOExperimentRunner(
        env_name=env_name,
        config=config,
        use_wandb=use_wandb,
        save_results=save_results
    )
    
    return runner.run_experiment()


def run_comparison_experiment(
    env_name: str = "CartPole-v1",
    cost_thresholds: List[float] = [0.05, 0.1, 0.2],
    total_timesteps: int = 100000,
    use_wandb: bool = True
) -> List[Dict[str, Any]]:
    """
    Run comparison experiments with different cost thresholds.
    
    Args:
        env_name: Name of the environment
        cost_thresholds: List of cost thresholds to test
        total_timesteps: Number of timesteps per experiment
        use_wandb: Whether to use W&B logging
        
    Returns:
        List of experiment results
    """
    results = []
    
    for threshold in cost_thresholds:
        print(f"\nRunning experiment with cost threshold: {threshold}")
        
        # Get base config
        config = EXPERIMENT_CONFIGS.get(env_name, CARTPOLE_RCPO_CONFIG.copy())
        config["cost_threshold"] = threshold
        config["total_timesteps"] = total_timesteps
        config["wandb_run_name"] = f"rcpo_{env_name}_threshold_{threshold}"
        
        # Run experiment
        runner = RCPOExperimentRunner(
            env_name=env_name,
            config=config,
            use_wandb=use_wandb,
            save_results=True
        )
        
        result = runner.run_experiment()
        results.append(result)
    
    return results


if __name__ == "__main__":
    # Example usage
    print("Running quick CartPole RCPO experiment...")
    results = run_quick_experiment(
        env_name="CartPole-v1",
        total_timesteps=50000,
        use_wandb=False,
        save_results=True
    )
    print(f"Experiment completed! Final reward: {results['final_reward']:.2f}")
