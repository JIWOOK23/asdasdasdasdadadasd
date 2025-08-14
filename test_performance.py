#!/usr/bin/env python3
"""
Performance test script for the yacht dice RL environment
Optimized for RTX 4060
"""

import time
import torch
import psutil
import os
from train import rollout_batch, VEC_ENVS

def test_performance():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Testing on device: {device}")
    
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name()}")
        print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f}GB")
    
    print(f"CPU cores: {psutil.cpu_count()}")
    print(f"RAM: {psutil.virtual_memory().total / 1024**3:.1f}GB")
    print(f"Vector environments: {VEC_ENVS}")
    
    # Warmup
    print("\nWarming up...")
    rollout_batch(vec_envs=32, device=device)
    
    # Performance test
    print("\nRunning performance test...")
    start_time = time.time()
    
    for i in range(10):
        batch_start = time.time()
        rollout_batch(vec_envs=VEC_ENVS, device=device)
        batch_time = time.time() - batch_start
        
        if device.type == "cuda":
            memory_used = torch.cuda.memory_allocated() / 1024**3
            print(f"Batch {i+1}/10: {batch_time:.2f}s, GPU Memory: {memory_used:.2f}GB")
        else:
            print(f"Batch {i+1}/10: {batch_time:.2f}s")
    
    total_time = time.time() - start_time
    avg_time = total_time / 10
    
    print(f"\nPerformance Results:")
    print(f"Average batch time: {avg_time:.2f}s")
    print(f"Games per second: {VEC_ENVS * 12 / avg_time:.1f}")  # 12 rounds per game
    print(f"Total test time: {total_time:.2f}s")
    
    if device.type == "cuda":
        print(f"Peak GPU memory: {torch.cuda.max_memory_allocated() / 1024**3:.2f}GB")

if __name__ == "__main__":
    test_performance()