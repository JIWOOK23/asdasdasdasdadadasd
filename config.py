"""
Configuration file for yacht dice RL training
Optimized for RTX 4060
"""

# Model Architecture
MODEL_CONFIG = {
    "hidden_sizes": [512, 512, 256],  # Efficient for RTX 4060
    "dropout": 0.1,
    "layer_norm": True,
}

# Training Parameters - Optimized for fast learning
TRAINING_CONFIG = {
    "replay_capacity": 6_000_000,  # Reduced for faster sampling
    "batch_size": 2048,  # Optimal for RTX 4060
    "learning_rate": 0.003,  # Higher for faster learning
    "weight_decay": 1e-4,  # Increased regularization
    "gamma": 0.95,  # Lower for faster convergence
    "target_tau": 0.01,
    "train_updates_per_rollout": 8,
}

# Exploration Parameters - Faster convergence
EXPLORATION_CONFIG = {
    "epsilon_start": 0.8,  # Start lower for faster exploitation
    "epsilon_min": 0.01,
    "epsilon_decay": 0.998,  # Faster decay
}

# Environment Parameters - Optimized for speed
ENV_CONFIG = {
    "vec_envs": 128,  # Parallel environments
    "total_episodes": 300,  # Reduced with early stopping
    "log_interval": 15,  # More frequent logging
}

# Reward Shaping
REWARD_CONFIG = {
    "bid_scale": 1000.0,
    "score_scale": 10000.0,
    "margin_scale": 10000.0,
    "bonus_weight": 0.05,
    "rare_combo_bonus": 1.5,
    "final_win_reward": 50.0,
}

# Performance Optimization
PERF_CONFIG = {
    "use_amp": True,  # Automatic Mixed Precision
    "compile_model": False,  # torch.compile (experimental)
    "benchmark_cudnn": True,
    "memory_cleanup_interval": 100,  # Episodes between cleanup
}