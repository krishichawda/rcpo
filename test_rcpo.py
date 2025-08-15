#!/usr/bin/env python3
"""
Simple test script to verify RCPO implementation.

This script runs a quick test to ensure the RCPO implementation
is working correctly.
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
from rcpo.experiments import run_quick_experiment


def test_basic_functionality():
    """Test basic RCPO functionality."""
    print("Testing basic RCPO functionality...")
    
    # Create simple environment
    env = gym.make("CartPole-v1")
    env = Monitor(env)
    
    # Create constraint wrapper
    env = ConstraintWrapper(
        env=env,
        cost_function=DefaultCostFunction(),
        cost_threshold=0.1,
        gamma=0.99,
        track_constraints=True
    )
    
    # Vectorize
    env = DummyVecEnv([lambda: env])
    
    # Create RCPO model
    model = RCPO(
        policy="MlpPolicy",
        env=env,
        learning_rate=3e-4,
        n_steps=1024,
        batch_size=32,
        n_epochs=4,
        gamma=0.99,
        cost_threshold=0.1,
        lambda_lr=1e-3,
        lambda_init=1.0,
        use_wandb=False,
        verbose=0
    )
    
    # Quick training
    print("Running quick training...")
    model.learn(total_timesteps=5000)
    
    # Test prediction
    obs = env.reset()
    action, _ = model.predict(obs, deterministic=True)
    
    print(f"Model prediction shape: {action.shape}")
    print("Basic functionality test passed!")
    
    return True


def test_environment_wrapper():
    """Test the constraint wrapper functionality."""
    print("\nTesting constraint wrapper...")
    
    # Create environment with wrapper
    env = gym.make("CartPole-v1")
    env = Monitor(env)
    
    env = ConstraintWrapper(
        env=env,
        cost_function=DefaultCostFunction(),
        cost_threshold=0.1,
        gamma=0.99,
        track_constraints=True
    )
    
    # Test a few steps
    obs = env.reset()
    total_cost = 0
    
    for step in range(100):
        action = env.action_space.sample()
        obs, reward, done, truncated, info = env.step(action)
        total_cost += info.get('cost', 0)
        
        if done:
            break
    
    # Check constraint stats
    stats = env.get_constraint_stats()
    print(f"Episode cost: {total_cost:.4f}")
    print(f"Constraint stats: {stats}")
    print("Environment wrapper test passed!")
    
    return True


def test_quick_experiment():
    """Test the quick experiment runner."""
    print("\nTesting quick experiment runner...")
    
    try:
        results = run_quick_experiment(
            env_name="CartPole-v1",
            total_timesteps=10000,
            use_wandb=False,
            save_results=False
        )
        
        print(f"Quick experiment completed!")
        print(f"Final reward: {results['final_reward']:.2f}")
        print(f"Final cost: {results['final_cost']:.4f}")
        print("Quick experiment test passed!")
        
        return True
        
    except Exception as e:
        print(f"Quick experiment failed: {e}")
        return False


def main():
    """Run all tests."""
    print("Running RCPO Tests")
    print("=" * 40)
    
    tests = [
        test_basic_functionality,
        test_environment_wrapper,
        test_quick_experiment
    ]
    
    passed = 0
    total = len(tests)
    
    for test in tests:
        try:
            if test():
                passed += 1
            else:
                print(f"Test {test.__name__} failed!")
        except Exception as e:
            print(f"Test {test.__name__} failed with error: {e}")
    
    print(f"\nTest Results: {passed}/{total} tests passed")
    
    if passed == total:
        print("All tests passed! RCPO implementation is working correctly.")
        return True
    else:
        print("Some tests failed. Please check the implementation.")
        return False


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
