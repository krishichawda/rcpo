# Reward Constrained Policy Optimization (RCPO)

This repository implements the Reward Constrained Policy Optimization (RCPO) algorithm from research literature in the stable-baselines3 framework, leveraging PyTorch and Weights & Biases for experimentation and tracking.

## Overview

RCPO is a safe reinforcement learning algorithm that optimizes a policy while satisfying constraints on expected costs. It extends the standard policy gradient methods to handle constrained optimization problems, making it suitable for safety-critical applications.

## Key Features

- **Constrained Policy Optimization**: Implements the core RCPO algorithm with Lagrangian multipliers
- **Stable-Baselines3 Integration**: Built on top of the stable-baselines3 framework
- **Weights & Biases Integration**: Comprehensive experiment tracking and visualization
- **Custom Environments**: Includes constraint-aware environment wrappers
- **Modular Design**: Easy to extend and customize for different domains

## Installation

```bash
pip install -r requirements.txt
```

## Quick Start

```python
from rcpo import RCPO
from rcpo.envs import ConstraintWrapper
import gymnasium as gym

# Create environment with constraints
env = ConstraintWrapper(gym.make('CartPole-v1'), cost_threshold=0.1)
model = RCPO('MlpPolicy', env, verbose=1)

# Train with constraint satisfaction
model.learn(total_timesteps=10000)
```

## Project Structure

```
rcpo/
├── __init__.py
├── rcpo.py              # Core RCPO algorithm implementation
├── envs.py              # Constraint-aware environment wrappers
├── utils.py             # Utility functions and helpers
├── experiments.py       # Experiment configurations and runners
└── examples/            # Example usage scripts
    ├── cartpole_rcpo.py
    └── pendulum_rcpo.py
```

## Algorithm Details

RCPO solves the constrained optimization problem:

```
maximize E[Σ γ^t r(s_t, a_t)]
subject to E[Σ γ^t c(s_t, a_t)] ≤ d
```

where:
- r(s, a) is the reward function
- c(s, a) is the cost function
- d is the cost threshold
- γ is the discount factor

The algorithm uses Lagrangian multipliers to handle the constraint and updates both the policy and the multiplier during training.

## Citation

If you use this implementation in your research, please cite:

```bibtex
@article{rcpo_paper,
  title={Reward Constrained Policy Optimization},
  author={Achiam, Joshua and Held, David and Tamar, Aviv and Abbeel, Pieter},
  journal={arXiv preprint arXiv:1705.10528},
  year={2017}
}
```

## License

MIT License
