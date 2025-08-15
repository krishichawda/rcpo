# Installation Guide

This guide will help you install and set up the RCPO (Reward Constrained Policy Optimization) implementation.

## Prerequisites

- Python 3.8 or higher
- pip (Python package installer)
- Git (optional, for cloning the repository)

## Installation Options

### Option 1: Install from Source (Recommended)

1. **Clone the repository:**
   ```bash
   git clone <repository-url>
   cd rcpo
   ```

2. **Create a virtual environment (recommended):**
   ```bash
   python -m venv rcpo_env
   source rcpo_env/bin/activate  # On Windows: rcpo_env\Scripts\activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Install the package in development mode:**
   ```bash
   pip install -e .
   ```

### Option 2: Install Dependencies Only

If you just want to install the dependencies without the package:

```bash
pip install -r requirements.txt
```

## Dependencies

The main dependencies include:

- **stable-baselines3** (>=2.0.0): Core RL framework
- **torch** (>=2.0.0): Deep learning backend
- **gymnasium** (>=0.29.0): Environment interface
- **wandb** (>=0.15.0): Experiment tracking
- **numpy** (>=1.24.0): Numerical computing
- **matplotlib** (>=3.7.0): Plotting
- **seaborn** (>=0.12.0): Statistical plotting
- **tqdm** (>=4.65.0): Progress bars

## Verification

After installation, you can verify that everything is working:

```bash
python test_rcpo.py
```

This will run a series of tests to ensure the implementation is working correctly.

## Quick Start

1. **Run the demo:**
   ```bash
   python demo.py
   ```

2. **Run an example experiment:**
   ```bash
   python examples/cartpole_rcpo.py
   ```

3. **Use in your own code:**
   ```python
   from rcpo import RCPO
   from rcpo.envs import ConstraintWrapper
   import gymnasium as gym
   
   # Create environment with constraints
   env = ConstraintWrapper(gym.make('CartPole-v1'), cost_threshold=0.1)
   model = RCPO('MlpPolicy', env, verbose=1)
   
   # Train
   model.learn(total_timesteps=10000)
   ```

## Troubleshooting

### Common Issues

1. **Import errors:**
   - Make sure you're in the correct directory
   - Check that all dependencies are installed
   - Verify Python version (3.8+)

2. **CUDA/GPU issues:**
   - Install PyTorch with CUDA support if needed
   - Set `device="cpu"` in RCPO constructor for CPU-only training

3. **Memory issues:**
   - Reduce batch size or number of steps
   - Use smaller environments for testing

4. **WandB issues:**
   - Set `use_wandb=False` to disable Weights & Biases
   - Or set up WandB account and login: `wandb login`

### Getting Help

If you encounter issues:

1. Check the error messages carefully
2. Verify your Python environment and dependencies
3. Try running the test script: `python test_rcpo.py`
4. Check the example scripts for usage patterns

## Development Setup

For developers who want to contribute:

1. **Install development dependencies:**
   ```bash
   pip install -e ".[dev]"
   ```

2. **Run tests:**
   ```bash
   python test_rcpo.py
   ```

3. **Code formatting:**
   ```bash
   black rcpo/
   ```

4. **Linting:**
   ```bash
   flake8 rcpo/
   ```

## Environment Setup for Different Platforms

### Windows

```bash
# Create virtual environment
python -m venv rcpo_env
rcpo_env\Scripts\activate

# Install dependencies
pip install -r requirements.txt
pip install -e .
```

### macOS/Linux

```bash
# Create virtual environment
python3 -m venv rcpo_env
source rcpo_env/bin/activate

# Install dependencies
pip install -r requirements.txt
pip install -e .
```

### Conda

```bash
# Create conda environment
conda create -n rcpo python=3.9
conda activate rcpo

# Install dependencies
pip install -r requirements.txt
pip install -e .
```

## Next Steps

After installation:

1. Read the [README.md](README.md) for an overview
2. Try the [demo.py](demo.py) script
3. Explore the [examples/](examples/) directory
4. Check the [documentation](docs/) for detailed usage

Happy learning with RCPO! 🚀
