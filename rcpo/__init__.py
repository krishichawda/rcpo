"""
Reward Constrained Policy Optimization (RCPO) implementation.

This package provides a complete implementation of the RCPO algorithm
for safe reinforcement learning with constraint satisfaction.
"""

from .rcpo import RCPO
from .envs import ConstraintWrapper, CostFunction
from .utils import setup_wandb, plot_constraint_violations

__version__ = "1.0.0"
__all__ = ["RCPO", "ConstraintWrapper", "CostFunction", "setup_wandb", "plot_constraint_violations"]
