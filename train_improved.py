#!/usr/bin/env python3
"""
Training script with all improvements:
1. Episode-based exponential epsilon decay (0.995 per episode)
2. Increased reward clipping to [-50, 50]
3. Battery death penalty (-1000) if stuck at minimum SOC
4. Extended training to 5000 episodes
"""

import argparse
from pathlib import Path
from src.optimize_hyperparameters import objective
import optuna

def main():
    parser = argparse.ArgumentParser(description='Train DQN agent with improvements')
    parser.add_argument('--episodes', type=int, default=5000, help='Number of training episodes')
    parser.add_argument('--trials', type=int, default=1, help='Number of Optuna trials')
    args = parser.parse_args()
    
    print("=" * 70)
    print("DQN AGENT TRAINING WITH IMPROVEMENTS")
    print("=" * 70)
    print(f"\n✓ Improvements enabled:")
    print(f"  1. Episode-based exponential epsilon decay (0.995 per episode)")
    print(f"  2. Reward clipping: [-50, 50] (was [-20, 20])")
    print(f"  3. Battery death penalty: -1000 if stuck at min SOC")
    print(f"  4. Training episodes: {args.episodes}")
    print(f"\n✓ Expected results:")
    print(f"  • Smoother reward curves (slower epsilon decay)")
    print(f"  • Better peak transaction learning (wider reward range)")
    print(f"  • Realistic battery management (death penalty)")
    print(f"  • Longer convergence time (more exploration)")
    print("\n" + "=" * 70)
    
    # Create a simple objective wrapper that uses fixed n_episodes
    def objective_fixed(trial):
        return objective(trial, force_linear_model=False, n_episodes_to_train=args.episodes)
    
    # Create study and optimize
    study = optuna.create_study(direction='maximize')
    study.optimize(objective_fixed, n_trials=args.trials)
    
    print(f"\n✓ Training complete!")
    print(f"  Best trial reward: {study.best_value:.4f}")
    print(f"  Best hyperparameters: {study.best_params}")

if __name__ == '__main__':
    main()
