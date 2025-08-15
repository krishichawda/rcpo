"""
Constraint-aware environment wrappers and cost functions for RCPO.
"""

import numpy as np
import gymnasium as gym
from gymnasium import spaces
from typing import Callable, Dict, Any, Optional, Tuple
from abc import ABC, abstractmethod


class CostFunction(ABC):
    """Abstract base class for cost functions."""
    
    @abstractmethod
    def __call__(self, state: np.ndarray, action: np.ndarray) -> float:
        """Compute the cost for a given state-action pair."""
        pass


class DefaultCostFunction(CostFunction):
    """Default cost function that can be customized for different environments."""
    
    def __init__(self, cost_type: str = "action_magnitude", **kwargs):
        """
        Initialize cost function.
        
        Args:
            cost_type: Type of cost function ('action_magnitude', 'state_violation', 'custom')
            **kwargs: Additional parameters for specific cost types
        """
        self.cost_type = cost_type
        self.kwargs = kwargs
        
        if cost_type == "state_violation":
            self.state_bounds = kwargs.get("state_bounds", None)
            if self.state_bounds is None:
                raise ValueError("state_bounds must be provided for state_violation cost type")
    
    def __call__(self, state: np.ndarray, action: np.ndarray) -> float:
        """Compute cost based on the specified cost type."""
        if self.cost_type == "action_magnitude":
            return np.linalg.norm(action) * 0.01  # Small penalty for large actions
        
        elif self.cost_type == "state_violation":
            return self._compute_state_violation_cost(state)
        
        elif self.cost_type == "custom":
            custom_func = self.kwargs.get("custom_func")
            if custom_func is None:
                raise ValueError("custom_func must be provided for custom cost type")
            return custom_func(state, action)
        
        else:
            raise ValueError(f"Unknown cost type: {self.cost_type}")
    
    def _compute_state_violation_cost(self, state: np.ndarray) -> float:
        """Compute cost based on state boundary violations."""
        cost = 0.0
        for i, (lower, upper) in enumerate(self.state_bounds):
            if state[i] < lower or state[i] > upper:
                cost += 1.0
        return cost


class ConstraintWrapper(gym.Wrapper):
    """
    Environment wrapper that adds constraint tracking for RCPO.
    
    This wrapper tracks costs and provides constraint violation information
    needed for the RCPO algorithm.
    """
    
    def __init__(
        self,
        env: gym.Env,
        cost_function: Optional[CostFunction] = None,
        cost_threshold: float = 0.1,
        gamma: float = 0.99,
        track_constraints: bool = True
    ):
        """
        Initialize the constraint wrapper.
        
        Args:
            env: The base environment to wrap
            cost_function: Function to compute costs (default: action magnitude)
            cost_threshold: Maximum allowed expected cost
            gamma: Discount factor for cost accumulation
            track_constraints: Whether to track constraint violations
        """
        super().__init__(env)
        
        self.cost_function = cost_function or DefaultCostFunction()
        self.cost_threshold = cost_threshold
        self.gamma = gamma
        self.track_constraints = track_constraints
        
        # Initialize tracking variables
        self.reset_tracking()
        
        # Extend observation space to include cost information if needed
        if track_constraints:
            self.observation_space = self._extend_observation_space()
    
    def reset_tracking(self):
        """Reset all tracking variables."""
        self.episode_costs = []
        self.episode_rewards = []
        self.episode_length = 0
        self.discounted_cost = 0.0
        self.discounted_reward = 0.0
        self.constraint_violations = []
    
    def _extend_observation_space(self) -> spaces.Box:
        """Extend observation space to include cost information."""
        original_space = self.env.observation_space
        
        if isinstance(original_space, spaces.Box):
            # Add cost-related features to observation
            low = np.concatenate([original_space.low, [0.0, 0.0]])  # cost, threshold
            high = np.concatenate([original_space.high, [np.inf, np.inf]])
            return spaces.Box(low=low, high=high, dtype=original_space.dtype)
        
        return original_space
    
    def _extend_observation(self, obs: np.ndarray) -> np.ndarray:
        """Extend observation with cost information."""
        if self.track_constraints:
            cost_info = np.array([self.discounted_cost, self.cost_threshold])
            return np.concatenate([obs, cost_info])
        return obs
    
    def reset(self, **kwargs) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Reset the environment and tracking variables."""
        obs, info = self.env.reset(**kwargs)
        self.reset_tracking()
        
        if self.track_constraints:
            obs = self._extend_observation(obs)
        
        return obs, info
    
    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        """Take a step in the environment and track costs."""
        obs, reward, terminated, truncated, info = self.env.step(action)
        
        # Compute cost for this step
        cost = self.cost_function(obs, action)
        
        # Update tracking variables
        self.episode_costs.append(cost)
        self.episode_rewards.append(reward)
        self.episode_length += 1
        
        # Update discounted values
        self.discounted_cost = self.gamma * self.discounted_cost + cost
        self.discounted_reward = self.gamma * self.discounted_reward + reward
        
        # Check constraint violation
        constraint_violation = self.discounted_cost > self.cost_threshold
        self.constraint_violations.append(constraint_violation)
        
        # Extend observation with cost information
        if self.track_constraints:
            obs = self._extend_observation(obs)
        
        # Add constraint information to info dict
        info.update({
            'cost': cost,
            'discounted_cost': self.discounted_cost,
            'constraint_violation': constraint_violation,
            'episode_costs': self.episode_costs.copy(),
            'episode_rewards': self.episode_rewards.copy(),
            'cost_threshold': self.cost_threshold
        })
        
        return obs, reward, terminated, truncated, info
    
    def get_constraint_stats(self) -> Dict[str, Any]:
        """Get constraint violation statistics."""
        if not self.constraint_violations:
            return {}
        
        violation_rate = np.mean(self.constraint_violations)
        avg_cost = np.mean(self.episode_costs) if self.episode_costs else 0.0
        total_cost = np.sum(self.episode_costs) if self.episode_costs else 0.0
        
        return {
            'violation_rate': violation_rate,
            'avg_cost': avg_cost,
            'total_cost': total_cost,
            'discounted_cost': self.discounted_cost,
            'cost_threshold': self.cost_threshold,
            'constraint_satisfied': self.discounted_cost <= self.cost_threshold
        }


# Pre-defined cost functions for common environments
class CartPoleCostFunction(CostFunction):
    """Cost function for CartPole environment."""
    
    def __init__(self, position_threshold: float = 2.4, angle_threshold: float = 0.209):
        self.position_threshold = position_threshold
        self.angle_threshold = angle_threshold
    
    def __call__(self, state: np.ndarray, action: np.ndarray) -> float:
        """Compute cost based on cart position and pole angle."""
        cart_pos, cart_vel, pole_ang, pole_vel = state
        
        # Cost for being too far from center
        position_cost = max(0, abs(cart_pos) - self.position_threshold)
        
        # Cost for pole angle being too large
        angle_cost = max(0, abs(pole_ang) - self.angle_threshold)
        
        return position_cost + angle_cost


class PendulumCostFunction(CostFunction):
    """Cost function for Pendulum environment."""
    
    def __init__(self, energy_threshold: float = 1.0):
        self.energy_threshold = energy_threshold
    
    def __call__(self, state: np.ndarray, action: np.ndarray) -> float:
        """Compute cost based on pendulum energy."""
        cos_theta, sin_theta, theta_dot = state
        
        # Compute pendulum energy (kinetic + potential)
        kinetic_energy = 0.5 * theta_dot**2
        potential_energy = 1.0 - cos_theta  # Normalized potential energy
        
        total_energy = kinetic_energy + potential_energy
        
        # Cost for high energy states
        return max(0, total_energy - self.energy_threshold)


class LunarLanderCostFunction(CostFunction):
    """Cost function for LunarLander environment."""
    
    def __init__(self, fuel_penalty: float = 0.1, crash_penalty: float = 1.0):
        self.fuel_penalty = fuel_penalty
        self.crash_penalty = crash_penalty
    
    def __call__(self, state: np.ndarray, action: np.ndarray) -> float:
        """Compute cost based on fuel usage and crash risk."""
        # Extract relevant state components
        x, y, vx, vy, angle, angular_vel, left_leg, right_leg = state
        
        # Fuel cost (penalty for using main engine)
        fuel_cost = self.fuel_penalty * abs(action[0]) if len(action) > 0 else 0
        
        # Crash risk cost (penalty for high velocity near ground)
        crash_risk = 0
        if y < 0.5:  # Near ground
            velocity_magnitude = np.sqrt(vx**2 + vy**2)
            crash_risk = self.crash_penalty * velocity_magnitude
        
        return fuel_cost + crash_risk
