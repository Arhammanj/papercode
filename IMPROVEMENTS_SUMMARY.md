# DQN Training Improvements Summary

This document summarizes the performance improvements made to the Deep Q-Network training for the microgrid environment.

## Changes Made

### 1. **Exponential Epsilon Decay** 
- **File**: `src/q_agent.py`, `src/optimize_hyperparameters.py`
- **Change**: Implemented exponential epsilon decay with decay factor 0.995 per episode
  - `epsilon_start = 1.0` (heavy exploration initially)
  - `epsilon_end = 0.05` (minimum exploration)
  - `epsilon_decay = 0.995` (0.5% reduction per episode)
- **Formula**: `epsilon(t) = max(epsilon_end, epsilon_start * (decay ** episode))`
- **Benefit**: Gradually shifts from exploration to exploitation over training, smoother convergence than linear decay

### 2. **Reward Clipping**
- **File**: `src/mg_env.py`
- **Change**: Added reward clipping to [-20, 20] in all reward functions:
  - `_simple_reward()`
  - `_simple_similar_reward()`
  - `_similar_factors_reward()`
  - `_price_aware_reward()`
  - `_profit_energy_soc_reward()`
- **Formula**: `reward = np.clip(reward, -20, 20)`
- **Benefit**: Prevents extreme reward values from destabilizing gradient updates in DQN, leads to more stable and faster learning

### 3. **Increased Battery Degradation Penalty**
- **File**: `src/mg_env.py`
- **Change**: Increased battery wear penalty coefficient from 0.01 to 0.05
  - Old: `0.01 * battery_cost`
  - New: `0.05 * battery_cost`
- **Updated in**: All reward functions that include battery degradation
- **Benefit**: Agent learns more realistic battery behavior and prioritizes energy efficiency

### 4. **Extended Training Duration**
- **File**: `src/optimize_hyperparameters.py`
- **Change**: Increased default training episodes from 2000 to 5000
  - `n_episodes_to_train: int = 5000` (was 2000)
- **Benefit**: Allows the agent more time to converge, especially important for complex microgrid environments with SOC dynamics

## Expected Improvements

1. **Smoother Reward Curves**: Exponential decay provides gradual exploration reduction; reward clipping prevents spikes from destabilizing learning
2. **Better Convergence**: Extended training (5000 vs 2000 episodes) allows complex patterns to emerge
3. **More Realistic Behavior**: Higher degradation penalty encourages energy-efficient strategies
4. **Faster Learning**: Bounded rewards improve gradient stability in DQN updates

## Files Modified

- `src/mg_env.py`: Reward functions with clipping and increased degradation penalty
- `src/q_agent.py`: Support for exponential epsilon decay
- `src/optimize_hyperparameters.py`: New hyperparameters and increased episode count

## Backward Compatibility

- Linear decay still works if `epsilon_decay=None` (uses `steps_epsilon_decay` parameter)
- Exponential decay is automatically selected when `epsilon_decay` is provided
- All changes are non-breaking for existing code

## Training Command

To train with the new improvements:

```python
python -m src.optimize_hyperparameters --episodes 5000
```

Or use the notebooks with default parameters which now use 5000 episodes and exponential decay.
