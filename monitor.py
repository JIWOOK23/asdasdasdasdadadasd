#!/usr/bin/env python3
"""
Training monitor for yacht dice RL
"""

import time
import torch
import matplotlib.pyplot as plt
import numpy as np
from collections import deque
import os

class TrainingMonitor:
    def __init__(self, window_size=100):
        self.rewards = deque(maxlen=window_size)
        self.losses = deque(maxlen=window_size)
        self.epsilons = deque(maxlen=window_size)
        self.win_rates = deque(maxlen=window_size)
        self.episode_times = deque(maxlen=window_size)
        
        self.start_time = time.time()
        
    def log_episode(self, reward, loss, epsilon, win_rate, episode_time):
        self.rewards.append(reward)
        self.losses.append(loss)
        self.epsilons.append(epsilon)
        self.win_rates.append(win_rate)
        self.episode_times.append(episode_time)
        
    def print_stats(self, episode):
        if len(self.rewards) == 0:
            return
            
        avg_reward = np.mean(self.rewards)
        avg_loss = np.mean(self.losses) if self.losses else 0
        current_epsilon = self.epsilons[-1] if self.epsilons else 0
        avg_win_rate = np.mean(self.win_rates) if self.win_rates else 0
        avg_time = np.mean(self.episode_times)
        
        elapsed = time.time() - self.start_time
        
        print(f"Episode {episode:4d} | "
              f"Reward: {avg_reward:7.2f} | "
              f"Loss: {avg_loss:6.4f} | "
              f"ε: {current_epsilon:.3f} | "
              f"Win%: {avg_win_rate*100:5.1f} | "
              f"Time: {avg_time:5.2f}s | "
              f"Total: {elapsed/60:5.1f}m")
              
        if torch.cuda.is_available():
            memory = torch.cuda.memory_allocated() / 1024**3
            print(f"GPU Memory: {memory:.2f}GB")
    
    def save_plots(self, save_dir="plots"):
        if not os.path.exists(save_dir):
            os.makedirs(save_dir)
            
        if len(self.rewards) < 10:
            return
            
        fig, axes = plt.subplots(2, 2, figsize=(12, 8))
        
        # Rewards
        axes[0, 0].plot(self.rewards)
        axes[0, 0].set_title('Average Reward')
        axes[0, 0].set_ylabel('Reward')
        
        # Win Rate
        axes[0, 1].plot(self.win_rates)
        axes[0, 1].set_title('Win Rate')
        axes[0, 1].set_ylabel('Win Rate')
        
        # Epsilon
        axes[1, 0].plot(self.epsilons)
        axes[1, 0].set_title('Exploration (Epsilon)')
        axes[1, 0].set_ylabel('Epsilon')
        
        # Episode Time
        axes[1, 1].plot(self.episode_times)
        axes[1, 1].set_title('Episode Time')
        axes[1, 1].set_ylabel('Time (s)')
        
        plt.tight_layout()
        plt.savefig(f"{save_dir}/training_progress.png")
        plt.close()

def create_simple_monitor():
    """Create a simple file-based monitor"""
    return TrainingMonitor()

if __name__ == "__main__":
    # Test the monitor
    monitor = TrainingMonitor()
    
    for i in range(100):
        reward = np.random.normal(1000, 200)
        loss = np.random.exponential(0.1)
        epsilon = max(0.02, 0.9 * (0.995 ** i))
        win_rate = 0.3 + 0.4 * (i / 100)
        episode_time = np.random.normal(2.5, 0.5)
        
        monitor.log_episode(reward, loss, epsilon, win_rate, episode_time)
        
        if (i + 1) % 10 == 0:
            monitor.print_stats(i + 1)
    
    monitor.save_plots()