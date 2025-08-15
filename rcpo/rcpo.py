"""
Core RCPO (Reward Constrained Policy Optimization) algorithm implementation.

This module implements the RCPO algorithm as an extension of stable-baselines3,
adding constraint handling through Lagrangian multipliers.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from typing import Dict, List, Optional, Tuple, Any, Type
from stable_baselines3.common.policies import ActorCriticPolicy
from stable_baselines3.common.vec_env import VecEnv
from stable_baselines3.common.buffers import RolloutBuffer
from stable_baselines3.common.type_aliases import GymEnv, MaybeCallback
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.utils import explained_variance, get_schedule_fn
from stable_baselines3.ppo import PPO
from stable_baselines3.ppo.policies import PPOPolicy
import wandb
import time


class RCPOPolicy(PPOPolicy):
    """
    Policy network for RCPO that includes constraint-aware components.
    
    Extends the standard PPO policy to handle constraint information
    in the observation space.
    """
    
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        
        # Add constraint-aware components if needed
        self.constraint_aware = kwargs.get('constraint_aware', True)
        
        if self.constraint_aware:
            # The observation space should already be extended by ConstraintWrapper
            # We just need to ensure the policy can handle the additional features
            pass
    
    def forward(self, obs: torch.Tensor, deterministic: bool = False) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Forward pass through the policy network.
        
        Args:
            obs: Observations (may include constraint information)
            deterministic: Whether to use deterministic actions
            
        Returns:
            actions, values, log_probs
        """
        return super().forward(obs, deterministic)


class RCPO(PPO):
    """
    Reward Constrained Policy Optimization (RCPO) algorithm.
    
    This implementation extends PPO to handle constrained optimization problems
    using Lagrangian multipliers to enforce cost constraints.
    """
    
    policy_aliases: Dict[str, Type[ActorCriticPolicy]] = {
        "MlpPolicy": RCPOPolicy,
        "CnnPolicy": RCPOPolicy,
    }
    
    def __init__(
        self,
        policy: str,
        env: GymEnv,
        learning_rate: float = 3e-4,
        n_steps: int = 2048,
        batch_size: int = 64,
        n_epochs: int = 10,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        clip_range: float = 0.2,
        clip_range_vf: Optional[float] = None,
        normalize_advantage: bool = True,
        ent_coef: float = 0.0,
        vf_coef: float = 0.5,
        max_grad_norm: float = 0.5,
        use_sde: bool = False,
        sde_sample_freq: int = -1,
        target_kl: Optional[float] = None,
        tensorboard_log: Optional[str] = None,
        policy_kwargs: Optional[Dict[str, Any]] = None,
        verbose: int = 0,
        seed: Optional[int] = None,
        device: str = "auto",
        _init_setup_model: bool = True,
        # RCPO-specific parameters
        cost_threshold: float = 0.1,
        lambda_lr: float = 1e-3,
        lambda_init: float = 1.0,
        lambda_max: float = 100.0,
        constraint_weight: float = 1.0,
        use_wandb: bool = False,
        wandb_project: str = "rcpo",
        wandb_run_name: Optional[str] = None,
    ):
        """
        Initialize RCPO algorithm.
        
        Args:
            policy: Policy type ('MlpPolicy', 'CnnPolicy', etc.)
            env: Training environment
            learning_rate: Learning rate for policy optimization
            n_steps: Number of steps per update
            batch_size: Batch size for training
            n_epochs: Number of epochs per update
            gamma: Discount factor
            gae_lambda: GAE lambda parameter
            clip_range: PPO clip range
            clip_range_vf: Value function clip range
            normalize_advantage: Whether to normalize advantages
            ent_coef: Entropy coefficient
            vf_coef: Value function coefficient
            max_grad_norm: Maximum gradient norm
            use_sde: Whether to use state-dependent exploration
            sde_sample_freq: SDE sampling frequency
            target_kl: Target KL divergence
            tensorboard_log: Tensorboard log directory
            policy_kwargs: Policy network arguments
            verbose: Verbosity level
            seed: Random seed
            device: Device to use ('auto', 'cpu', 'cuda')
            _init_setup_model: Whether to initialize the model
            cost_threshold: Maximum allowed expected cost
            lambda_lr: Learning rate for Lagrangian multiplier
            lambda_init: Initial value for Lagrangian multiplier
            lambda_max: Maximum value for Lagrangian multiplier
            constraint_weight: Weight for constraint loss
            use_wandb: Whether to use Weights & Biases logging
            wandb_project: W&B project name
            wandb_run_name: W&B run name
        """
        # RCPO-specific parameters
        self.cost_threshold = cost_threshold
        self.lambda_lr = lambda_lr
        self.lambda_init = lambda_init
        self.lambda_max = lambda_max
        self.constraint_weight = constraint_weight
        self.use_wandb = use_wandb
        self.wandb_project = wandb_project
        self.wandb_run_name = wandb_run_name
        
        # Initialize Lagrangian multiplier
        self.lambda_param = torch.tensor(lambda_init, requires_grad=True, device=device)
        self.lambda_optimizer = optim.Adam([self.lambda_param], lr=lambda_lr)
        
        # Initialize W&B if requested
        if use_wandb:
            self._setup_wandb()
        
        # Call parent constructor
        super().__init__(
            policy=policy,
            env=env,
            learning_rate=learning_rate,
            n_steps=n_steps,
            batch_size=batch_size,
            n_epochs=n_epochs,
            gamma=gamma,
            gae_lambda=gae_lambda,
            clip_range=clip_range,
            clip_range_vf=clip_range_vf,
            normalize_advantage=normalize_advantage,
            ent_coef=ent_coef,
            vf_coef=vf_coef,
            max_grad_norm=max_grad_norm,
            use_sde=use_sde,
            sde_sample_freq=sde_sample_freq,
            target_kl=target_kl,
            tensorboard_log=tensorboard_log,
            policy_kwargs=policy_kwargs,
            verbose=verbose,
            seed=seed,
            device=device,
            _init_setup_model=_init_setup_model,
        )
        
        # RCPO-specific tracking
        self.constraint_violations = []
        self.episode_costs = []
        self.lambda_history = []
        self.constraint_losses = []
    
    def _setup_wandb(self):
        """Initialize Weights & Biases logging."""
        if self.wandb_run_name is None:
            self.wandb_run_name = f"rcpo_{int(time.time())}"
        
        wandb.init(
            project=self.wandb_project,
            name=self.wandb_run_name,
            config={
                "algorithm": "RCPO",
                "cost_threshold": self.cost_threshold,
                "lambda_lr": self.lambda_lr,
                "lambda_init": self.lambda_init,
                "constraint_weight": self.constraint_weight,
                "learning_rate": self.learning_rate,
                "n_steps": self.n_steps,
                "batch_size": self.batch_size,
                "n_epochs": self.n_epochs,
                "gamma": self.gamma,
                "gae_lambda": self.gae_lambda,
                "clip_range": self.clip_range,
                "ent_coef": self.ent_coef,
                "vf_coef": self.vf_coef,
                "max_grad_norm": self.max_grad_norm,
            }
        )
    
    def _setup_model(self) -> None:
        """Set up the model and training components."""
        super()._setup_model()
        
        # Ensure lambda parameter is on the correct device
        self.lambda_param = self.lambda_param.to(self.device)
    
    def collect_rollouts(
        self,
        env: VecEnv,
        callback: BaseCallback,
        rollout_buffer: RolloutBuffer,
        n_rollout_steps: int,
    ) -> bool:
        """
        Collect rollouts and compute costs for constraint handling.
        
        Args:
            env: Vectorized environment
            callback: Callback for monitoring
            rollout_buffer: Buffer to store rollouts
            n_rollout_steps: Number of steps to collect
            
        Returns:
            Whether to continue training
        """
        # Collect rollouts using parent method
        continue_training = super().collect_rollouts(env, callback, rollout_buffer, n_rollout_steps)
        
        # Extract cost information from the environment
        if hasattr(env, 'envs') and len(env.envs) > 0:
            # Get cost information from the first environment (assuming all are similar)
            first_env = env.envs[0]
            if hasattr(first_env, 'get_constraint_stats'):
                constraint_stats = first_env.get_constraint_stats()
                if constraint_stats:
                    self.constraint_violations.append(constraint_stats.get('violation_rate', 0.0))
                    self.episode_costs.append(constraint_stats.get('avg_cost', 0.0))
        
        return continue_training
    
    def train(self) -> None:
        """
        Train the policy with constraint handling.
        
        This method extends the standard PPO training to include
        Lagrangian multiplier updates for constraint satisfaction.
        """
        # Get rollout data
        rollout_buffer = self.rollout_buffer
        rollout_buffer.reset()
        
        # Collect rollouts
        self.collect_rollouts(
            self.env,
            self.callback,
            rollout_buffer,
            self.n_steps,
        )
        
        # Compute advantages and returns
        with torch.no_grad():
            # Compute value for the last timestep
            obs = torch.as_tensor(rollout_buffer.observations).to(self.device)
            last_values = self.policy.predict_values(obs)[rollout_buffer.buffer_size]
            
            # Compute advantages and returns
            rollout_buffer.compute_returns_and_advantage(
                last_values=last_values, dones=rollout_buffer.episode_starts
            )
        
        # Extract cost information from rollouts
        episode_costs = self._extract_episode_costs(rollout_buffer)
        
        # Update Lagrangian multiplier
        self._update_lambda(episode_costs)
        
        # Train policy with constraint-aware loss
        self._train_policy_with_constraints(rollout_buffer, episode_costs)
        
        # Log training information
        self._log_training_info(episode_costs)
    
    def _extract_episode_costs(self, rollout_buffer: RolloutBuffer) -> List[float]:
        """Extract episode costs from rollout buffer."""
        episode_costs = []
        
        # This is a simplified extraction - in practice, you'd need to
        # track costs more carefully through the rollout collection
        if hasattr(rollout_buffer, 'infos'):
            for info in rollout_buffer.infos:
                if isinstance(info, dict) and 'cost' in info:
                    episode_costs.append(info['cost'])
        
        # If no costs found, use a default value
        if not episode_costs:
            episode_costs = [0.0] * rollout_buffer.buffer_size
        
        return episode_costs
    
    def _update_lambda(self, episode_costs: List[float]) -> None:
        """
        Update the Lagrangian multiplier based on constraint violations.
        
        Args:
            episode_costs: List of episode costs
        """
        if not episode_costs:
            return
        
        # Compute average cost
        avg_cost = np.mean(episode_costs)
        
        # Compute constraint violation
        constraint_violation = avg_cost - self.cost_threshold
        
        # Update lambda using gradient ascent
        self.lambda_optimizer.zero_grad()
        
        # Lagrangian loss: maximize lambda * (cost - threshold)
        # This encourages lambda to increase when constraints are violated
        lambda_loss = -self.lambda_param * constraint_violation
        lambda_loss.backward()
        
        self.lambda_optimizer.step()
        
        # Clamp lambda to reasonable bounds
        with torch.no_grad():
            self.lambda_param.clamp_(0.0, self.lambda_max)
        
        # Store lambda value for logging
        self.lambda_history.append(self.lambda_param.item())
    
    def _train_policy_with_constraints(
        self, 
        rollout_buffer: RolloutBuffer, 
        episode_costs: List[float]
    ) -> None:
        """
        Train the policy with constraint-aware loss function.
        
        Args:
            rollout_buffer: Buffer containing rollout data
            episode_costs: List of episode costs
        """
        # Prepare data
        actions = rollout_buffer.actions
        old_values = rollout_buffer.values
        old_log_prob = rollout_buffer.log_probs
        advantages = rollout_buffer.advantages
        returns = rollout_buffer.returns
        
        # Convert to tensors
        actions = torch.as_tensor(actions).to(self.device)
        old_values = torch.as_tensor(old_values).to(self.device)
        old_log_prob = torch.as_tensor(old_log_prob).to(self.device)
        advantages = torch.as_tensor(advantages).to(self.device)
        returns = torch.as_tensor(returns).to(self.device)
        
        # Get observations
        obs = torch.as_tensor(rollout_buffer.observations).to(self.device)
        
        # Training loop
        for epoch in range(self.n_epochs):
            # Do a complete pass on the rollout buffer
            for batch_data in self._get_batches(rollout_buffer, self.batch_size):
                batch_obs, batch_actions, batch_old_values, batch_old_log_prob, batch_advantages, batch_returns = batch_data
                
                # Forward pass
                values, log_prob, entropy = self.policy.evaluate_actions(
                    batch_obs, batch_actions
                )
                
                # Compute policy loss (standard PPO)
                ratio = torch.exp(log_prob - batch_old_log_prob)
                surr1 = ratio * batch_advantages
                surr2 = torch.clamp(ratio, 1 - self.clip_range, 1 + self.clip_range) * batch_advantages
                policy_loss = -torch.min(surr1, surr2).mean()
                
                # Compute value loss
                value_loss = nn.functional.mse_loss(values, batch_returns)
                
                # Compute constraint loss
                constraint_loss = self._compute_constraint_loss(batch_obs, batch_actions)
                
                # Total loss with constraint penalty
                lambda_val = self.lambda_param.detach()
                total_loss = (
                    policy_loss 
                    + self.vf_coef * value_loss 
                    - self.ent_coef * entropy.mean()
                    + lambda_val * constraint_loss
                )
                
                # Optimize
                self.policy.optimizer.zero_grad()
                total_loss.backward()
                nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
                self.policy.optimizer.step()
                
                # Store constraint loss for logging
                self.constraint_losses.append(constraint_loss.item())
    
    def _compute_constraint_loss(self, obs: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        """
        Compute constraint loss based on expected cost.
        
        Args:
            obs: Observations
            actions: Actions
            
        Returns:
            Constraint loss
        """
        # This is a simplified constraint loss
        # In practice, you'd compute the expected cost more carefully
        
        # For now, use action magnitude as a proxy for cost
        action_cost = torch.norm(actions, dim=-1).mean()
        
        # Constraint violation: cost - threshold
        constraint_violation = torch.relu(action_cost - self.cost_threshold)
        
        return constraint_violation
    
    def _get_batches(self, rollout_buffer: RolloutBuffer, batch_size: int):
        """Generate batches from rollout buffer."""
        buffer_size = rollout_buffer.buffer_size
        indices = np.random.permutation(buffer_size)
        
        for start_idx in range(0, buffer_size, batch_size):
            end_idx = min(start_idx + batch_size, buffer_size)
            batch_indices = indices[start_idx:end_idx]
            
            yield (
                torch.as_tensor(rollout_buffer.observations[batch_indices]).to(self.device),
                torch.as_tensor(rollout_buffer.actions[batch_indices]).to(self.device),
                torch.as_tensor(rollout_buffer.values[batch_indices]).to(self.device),
                torch.as_tensor(rollout_buffer.log_probs[batch_indices]).to(self.device),
                torch.as_tensor(rollout_buffer.advantages[batch_indices]).to(self.device),
                torch.as_tensor(rollout_buffer.returns[batch_indices]).to(self.device),
            )
    
    def _log_training_info(self, episode_costs: List[float]) -> None:
        """Log training information including constraint statistics."""
        if not episode_costs:
            return
        
        avg_cost = np.mean(episode_costs)
        constraint_violation = avg_cost - self.cost_threshold
        lambda_val = self.lambda_param.item()
        
        # Log to W&B if enabled
        if self.use_wandb:
            wandb.log({
                "train/avg_cost": avg_cost,
                "train/constraint_violation": constraint_violation,
                "train/lambda": lambda_val,
                "train/constraint_satisfied": constraint_violation <= 0,
                "train/avg_constraint_loss": np.mean(self.constraint_losses[-100:]) if self.constraint_losses else 0.0,
            })
        
        # Log to console
        if self.verbose >= 1:
            print(f"Avg Cost: {avg_cost:.4f}, Constraint Violation: {constraint_violation:.4f}, Lambda: {lambda_val:.4f}")
    
    def learn(
        self,
        total_timesteps: int,
        callback: MaybeCallback = None,
        log_interval: int = 1,
        eval_env: Optional[GymEnv] = None,
        eval_freq: int = -1,
        n_eval_episodes: int = 5,
        tb_log_name: str = "RCPO",
        eval_log_path: Optional[str] = None,
        reset_num_timesteps: bool = True,
    ) -> "RCPO":
        """
        Learn the policy with constraint satisfaction.
        
        Args:
            total_timesteps: Total number of timesteps to train
            callback: Callback for monitoring
            log_interval: Logging interval
            eval_env: Environment for evaluation
            eval_freq: Evaluation frequency
            n_eval_episodes: Number of evaluation episodes
            tb_log_name: Tensorboard log name
            eval_log_path: Evaluation log path
            reset_num_timesteps: Whether to reset timestep counter
            
        Returns:
            Self for chaining
        """
        # Call parent learn method
        return super().learn(
            total_timesteps=total_timesteps,
            callback=callback,
            log_interval=log_interval,
            eval_env=eval_env,
            eval_freq=eval_freq,
            n_eval_episodes=n_eval_episodes,
            tb_log_name=tb_log_name,
            eval_log_path=eval_log_path,
            reset_num_timesteps=reset_num_timesteps,
        )
    
    def save(self, path: str) -> None:
        """Save the model including RCPO-specific parameters."""
        super().save(path)
        
        # Save RCPO-specific parameters
        rcpo_params = {
            'lambda_param': self.lambda_param.item(),
            'cost_threshold': self.cost_threshold,
            'lambda_lr': self.lambda_lr,
            'lambda_max': self.lambda_max,
            'constraint_weight': self.constraint_weight,
        }
        
        import pickle
        with open(f"{path}_rcpo_params.pkl", 'wb') as f:
            pickle.dump(rcpo_params, f)
    
    def load(self, path: str) -> None:
        """Load the model including RCPO-specific parameters."""
        super().load(path)
        
        # Load RCPO-specific parameters
        import pickle
        try:
            with open(f"{path}_rcpo_params.pkl", 'rb') as f:
                rcpo_params = pickle.load(f)
            
            self.lambda_param = torch.tensor(rcpo_params['lambda_param'], device=self.device)
            self.cost_threshold = rcpo_params['cost_threshold']
            self.lambda_lr = rcpo_params['lambda_lr']
            self.lambda_max = rcpo_params['lambda_max']
            self.constraint_weight = rcpo_params['constraint_weight']
        except FileNotFoundError:
            print("Warning: RCPO parameters not found, using defaults")
    
    def get_constraint_stats(self) -> Dict[str, Any]:
        """Get constraint satisfaction statistics."""
        return {
            'lambda_history': self.lambda_history,
            'constraint_violations': self.constraint_violations,
            'episode_costs': self.episode_costs,
            'constraint_losses': self.constraint_losses,
            'current_lambda': self.lambda_param.item(),
            'cost_threshold': self.cost_threshold,
        }
