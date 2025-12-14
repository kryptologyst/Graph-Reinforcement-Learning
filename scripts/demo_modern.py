#!/usr/bin/env python3
"""Demonstration script for the modernized Graph RL implementation."""

import sys
import os
import torch
import numpy as np
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent.parent / "src"))

from src.data.environment import GraphMazeEnvironment
from src.models.agents import QLearningAgent, DQNAgent, A2CAgent
from src.utils import set_seed, get_device, setup_logging


def demonstrate_q_learning():
    """Demonstrate Q-Learning agent."""
    print("=" * 60)
    print("DEMONSTRATING Q-LEARNING AGENT")
    print("=" * 60)
    
    # Create environment
    env = GraphMazeEnvironment(grid_size=5, goal_position=24, device="cpu")
    
    # Create agent
    agent = QLearningAgent(
        state_size=env.num_nodes,
        action_size=env.num_nodes,
        learning_rate=0.1,
        gamma=0.9,
        epsilon=0.2
    )
    
    print(f"Environment: {env.grid_size}x{env.grid_size} grid")
    print(f"Goal position: {env.goal_position}")
    print(f"Number of nodes: {env.num_nodes}")
    
    # Train agent
    print("\nTraining Q-Learning agent...")
    episode_rewards = []
    
    for episode in range(500):
        state = env.reset()
        episode_reward = 0
        
        while not env.is_terminal():
            valid_actions = env.get_valid_actions()
            action = agent.act(state.current_node, valid_actions)
            next_state, reward, done, info = env.step(action)
            
            agent.learn(state.current_node, action, reward, next_state.current_node, done)
            
            state = next_state
            episode_reward += reward
        
        episode_rewards.append(episode_reward)
        
        if episode % 100 == 0:
            avg_reward = np.mean(episode_rewards[-100:])
            print(f"Episode {episode}: Avg Reward = {avg_reward:.2f}")
    
    # Test learned policy
    print("\nTesting learned policy...")
    state = env.reset()
    path = [state.current_node]
    
    while not env.is_terminal():
        valid_actions = env.get_valid_actions()
        action = agent.act(state.current_node, valid_actions)
        next_state, reward, done, info = env.step(action)
        path.append(next_state.current_node)
        state = next_state
    
    print(f"Learned path: {path}")
    print(f"Path length: {len(path) - 1}")
    print(f"Final reward: {env.episode_reward:.2f}")
    
    return agent, path


def demonstrate_dqn():
    """Demonstrate DQN agent with GNN."""
    print("\n" + "=" * 60)
    print("DEMONSTRATING DQN AGENT WITH GRAPH NEURAL NETWORK")
    print("=" * 60)
    
    # Create environment
    env = GraphMazeEnvironment(grid_size=5, goal_position=24, device="cpu")
    
    # Create DQN agent
    agent = DQNAgent(
        input_dim=env.get_observation_space_size(),
        hidden_dim=64,
        num_actions=env.get_action_space_size(),
        learning_rate=0.001,
        gamma=0.95,
        epsilon_start=1.0,
        epsilon_end=0.01,
        epsilon_decay=0.995,
        buffer_size=10000,
        batch_size=32,
        device="cpu",
        layer_type="gcn"
    )
    
    print(f"DQN Agent with GCN layers")
    print(f"Input dimension: {env.get_observation_space_size()}")
    print(f"Hidden dimension: 64")
    print(f"Number of actions: {env.get_action_space_size()}")
    
    # Train agent
    print("\nTraining DQN agent...")
    episode_rewards = []
    losses = []
    
    for episode in range(200):
        state = env.reset()
        episode_reward = 0
        
        while not env.is_terminal():
            valid_actions = env.get_valid_actions()
            action = agent.act(state, valid_actions)
            next_state, reward, done, info = env.step(action)
            
            agent.store_experience(state, action, reward, next_state, done)
            
            if len(agent.replay_buffer) >= agent.batch_size:
                loss = agent.learn(agent.replay_buffer.buffer)
                losses.append(loss)
            
            state = next_state
            episode_reward += reward
        
        episode_rewards.append(episode_reward)
        
        if episode % 50 == 0:
            avg_reward = np.mean(episode_rewards[-50:])
            avg_loss = np.mean(losses[-50:]) if losses else 0
            print(f"Episode {episode}: Avg Reward = {avg_reward:.2f}, Avg Loss = {avg_loss:.4f}")
    
    # Test learned policy
    print("\nTesting learned policy...")
    state = env.reset()
    path = [state.current_node]
    
    while not env.is_terminal():
        valid_actions = env.get_valid_actions()
        action = agent.act(state, valid_actions)
        next_state, reward, done, info = env.step(action)
        path.append(next_state.current_node)
        state = next_state
    
    print(f"Learned path: {path}")
    print(f"Path length: {len(path) - 1}")
    print(f"Final reward: {env.episode_reward:.2f}")
    
    return agent, path


def demonstrate_a2c():
    """Demonstrate A2C agent."""
    print("\n" + "=" * 60)
    print("DEMONSTRATING A2C AGENT WITH GRAPH NEURAL NETWORK")
    print("=" * 60)
    
    # Create environment
    env = GraphMazeEnvironment(grid_size=5, goal_position=24, device="cpu")
    
    # Create A2C agent
    agent = A2CAgent(
        input_dim=env.get_observation_space_size(),
        hidden_dim=64,
        num_actions=env.get_action_space_size(),
        learning_rate=0.001,
        gamma=0.95,
        device="cpu",
        layer_type="gcn"
    )
    
    print(f"A2C Agent with GCN layers")
    print(f"Input dimension: {env.get_observation_space_size()}")
    print(f"Hidden dimension: 64")
    print(f"Number of actions: {env.get_action_space_size()}")
    
    # Train agent
    print("\nTraining A2C agent...")
    episode_rewards = []
    losses = []
    
    for episode in range(200):
        state = env.reset()
        episode_reward = 0
        step_count = 0
        
        while not env.is_terminal():
            valid_actions = env.get_valid_actions()
            action, log_prob, value = agent.act(state, valid_actions)
            next_state, reward, done, info = env.step(action)
            
            agent.store_experience(state, action, reward, log_prob, value, done)
            
            # Learn every few steps
            if step_count % 10 == 0:
                loss_dict = agent.learn()
                if loss_dict:
                    losses.append(loss_dict.get("total_loss", 0))
            
            state = next_state
            episode_reward += reward
            step_count += 1
        
        episode_rewards.append(episode_reward)
        
        if episode % 50 == 0:
            avg_reward = np.mean(episode_rewards[-50:])
            avg_loss = np.mean(losses[-50:]) if losses else 0
            print(f"Episode {episode}: Avg Reward = {avg_reward:.2f}, Avg Loss = {avg_loss:.4f}")
    
    # Test learned policy
    print("\nTesting learned policy...")
    state = env.reset()
    path = [state.current_node]
    
    while not env.is_terminal():
        valid_actions = env.get_valid_actions()
        action, log_prob, value = agent.act(state, valid_actions)
        next_state, reward, done, info = env.step(action)
        path.append(next_state.current_node)
        state = next_state
    
    print(f"Learned path: {path}")
    print(f"Path length: {len(path) - 1}")
    print(f"Final reward: {env.episode_reward:.2f}")
    
    return agent, path


def compare_algorithms():
    """Compare different algorithms."""
    print("\n" + "=" * 60)
    print("ALGORITHM COMPARISON SUMMARY")
    print("=" * 60)
    
    print("Q-Learning:")
    print("- Tabular method, suitable for small state spaces")
    print("- Fast training, guaranteed convergence")
    print("- Memory efficient")
    print("- Limited scalability")
    
    print("\nDQN with GNN:")
    print("- Deep neural network with experience replay")
    print("- Handles large state spaces")
    print("- Uses graph structure information")
    print("- More sample efficient than Q-Learning")
    
    print("\nA2C with GNN:")
    print("- Actor-Critic method with policy gradients")
    print("- Learns both policy and value function")
    print("- Good balance between sample efficiency and stability")
    print("- Continuous action spaces support")
    
    print("\nKey Improvements in Modern Implementation:")
    print("- Graph Neural Networks for state representation")
    print("- Multiple RL algorithms for comparison")
    print("- Comprehensive evaluation metrics")
    print("- Interactive visualization and demo")
    print("- Type hints and documentation")
    print("- Reproducible experiments with seeding")
    print("- Model checkpointing and training curves")


def main():
    """Main demonstration function."""
    print("GRAPH REINFORCEMENT LEARNING - MODERNIZED IMPLEMENTATION")
    print("=" * 80)
    
    # Set random seed for reproducibility
    set_seed(42)
    
    # Setup logging
    setup_logging("INFO")
    
    # Demonstrate different algorithms
    q_agent, q_path = demonstrate_q_learning()
    dqn_agent, dqn_path = demonstrate_dqn()
    a2c_agent, a2c_path = demonstrate_a2c()
    
    # Compare algorithms
    compare_algorithms()
    
    print("\n" + "=" * 80)
    print("DEMONSTRATION COMPLETED!")
    print("=" * 80)
    
    print("\nNext Steps:")
    print("1. Run the interactive demo: streamlit run demo/app.py")
    print("2. Train with custom config: python src/train/trainer.py --config configs/config.yaml")
    print("3. Run tests: python -m pytest tests/")
    print("4. Explore the codebase in src/ directory")
    
    print("\nKey Files:")
    print("- src/data/environment.py: Graph environment implementation")
    print("- src/models/gnn_models.py: Graph Neural Network architectures")
    print("- src/models/agents.py: Reinforcement Learning agents")
    print("- src/train/trainer.py: Training script")
    print("- demo/app.py: Interactive Streamlit demo")
    print("- configs/config.yaml: Configuration file")


if __name__ == "__main__":
    main()
