# Yacht Dice RL Environment

A high-performance reinforcement learning environment for the Yacht dice game, optimized for RTX 4060.

## Features

- **Optimized for RTX 4060**: Efficient memory usage and batch processing
- **Advanced RL Techniques**: Double DQN, Dueling Networks, Experience Replay
- **Smart Opponents**: Multiple opponent profiles with different strategies
- **Performance Monitoring**: Real-time training metrics and visualization
- **Configurable**: Easy parameter tuning through config files

## Quick Start

### 1. Install Dependencies
```bash
pip install torch torchvision numpy matplotlib psutil
```

### 2. Test Performance
```bash
python test_performance.py
```

### 3. Start Training
```bash
python train.py
```

### 4. Monitor Training
```bash
python monitor.py
```

## Configuration

Edit `config.py` to adjust training parameters:

- **Model size**: Adjust `hidden_sizes` for your GPU memory
- **Batch size**: Optimize for your hardware (2048 works well for RTX 4060)
- **Learning rate**: Start with 0.001, adjust based on convergence
- **Vector environments**: More parallel envs = faster training but more memory

## Performance Expectations (RTX 4060)

- **Training speed**: ~2-3 seconds per batch (128 parallel games)
- **Memory usage**: ~4-6GB GPU memory
- **Convergence**: ~200-500 episodes for decent performance

## Game Rules

The environment implements the Korean Yacht dice game:
- 13 rounds per game
- Bidding phase (choose dice group A or B)
- Scoring phase (place dice in scoring categories)
- 12 scoring categories: 6 upper section + 6 combinations
- Upper section bonus: 35,000 points if sum ≥ 63,000

## Architecture

- **State Space**: 26 dimensions (dice counts, used rules, game state)
- **Action Space**: 20 actions (2 groups × 10 bid amounts)
- **Network**: Dueling DQN with LayerNorm and Dropout
- **Training**: Double DQN with soft target updates

## Files

- `train.py`: Main training script
- `config.py`: Configuration parameters
- `test_performance.py`: Performance benchmarking
- `monitor.py`: Training monitoring and visualization
- `rules.md`: Detailed game rules (Korean)

## Tips for RTX 4060

1. **Memory Management**: The environment automatically manages GPU memory
2. **Batch Size**: 2048 is optimal, reduce if you get OOM errors
3. **Vector Envs**: 128 parallel environments balance speed and memory
4. **Mixed Precision**: Enabled by default for better performance

## Troubleshooting

**Out of Memory**: Reduce `batch_size` or `vec_envs` in config.py
**Slow Training**: Increase `batch_size` if you have memory headroom
**Poor Convergence**: Adjust learning rate or reward scaling

## Advanced Usage

### Custom Strategies
Modify the `StrategyProfile` class to create new opponent behaviors.

### Reward Shaping
Adjust reward weights in `REWARD_CONFIG` for different learning objectives.

### Model Architecture
Change `MODEL_CONFIG` to experiment with different network sizes.