#!/usr/bin/env python3
"""Script to run the original Graph RL implementation for comparison."""

import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
import random


def run_original_implementation():
    """Run the original Graph RL implementation."""
    print("Running original Graph RL implementation...")
    
    # 1. Create a simple graph as environment
    G = nx.grid_2d_graph(5, 5)  # 5x5 grid
    G = nx.convert_node_labels_to_integers(G)
    state_space = list(G.nodes())
    action_space = {s: list(G.neighbors(s)) for s in state_space}
    goal_state = 24  # Bottom-right corner
    
    # 2. Initialize Q-table
    Q = np.zeros((len(state_space), len(state_space)))
    alpha = 0.1     # learning rate
    gamma = 0.9     # discount factor
    epsilon = 0.2   # exploration rate
    
    # 3. Define reward function
    def reward(s):
        return 10 if s == goal_state else -1
    
    # 4. Q-learning loop
    print("Training Q-Learning agent...")
    for episode in range(1000):
        state = random.choice(state_space)
        while state != goal_state:
            # Epsilon-greedy action
            if random.random() < epsilon:
                next_state = random.choice(action_space[state])
            else:
                next_state = max(action_space[state], key=lambda a: Q[state, a])
            
            r = reward(next_state)
            Q[state, next_state] += alpha * (r + gamma * np.max(Q[next_state]) - Q[state, next_state])
            state = next_state
    
    # 5. Test learned policy from node 0
    print("Testing learned policy...")
    path = [0]
    current = 0
    while current != goal_state:
        next_node = max(action_space[current], key=lambda a: Q[current, a])
        path.append(next_node)
        current = next_node
    
    print(f"Learned path from node 0 to goal: {path}")
    print(f"Path length: {len(path) - 1}")
    
    # 6. Visualize graph and path
    print("Creating visualization...")
    pos = nx.spring_layout(G)
    plt.figure(figsize=(10, 8))
    nx.draw(G, pos, with_labels=True, node_color='lightgray', node_size=500)
    nx.draw_networkx_nodes(G, pos, nodelist=path, node_color='orange', node_size=700)
    nx.draw_networkx_edges(G, pos, edgelist=[(path[i], path[i+1]) for i in range(len(path)-1)], 
                          edge_color='red', width=3)
    plt.title("Original Graph RL: Learned Path from Node 0 to Goal")
    plt.savefig("original_implementation.png", dpi=300, bbox_inches='tight')
    plt.show()
    
    return Q, path


def compare_with_modern():
    """Compare with modern implementation."""
    print("\n" + "="*50)
    print("COMPARISON WITH MODERN IMPLEMENTATION")
    print("="*50)
    
    print("Original Implementation:")
    print("- Simple Q-Learning with tabular method")
    print("- Fixed 5x5 grid environment")
    print("- Basic reward function")
    print("- No neural networks or GNNs")
    print("- Limited visualization")
    
    print("\nModern Implementation:")
    print("- Multiple RL algorithms (Q-Learning, DQN, A2C)")
    print("- Graph Neural Networks (GCN, GAT, GIN)")
    print("- Configurable environment parameters")
    print("- Comprehensive evaluation metrics")
    print("- Interactive Streamlit demo")
    print("- Type hints and documentation")
    print("- Reproducible with seeding")
    print("- Model checkpointing")
    print("- Training curves and analysis")


if __name__ == "__main__":
    # Run original implementation
    Q_table, learned_path = run_original_implementation()
    
    # Show comparison
    compare_with_modern()
    
    print(f"\nOriginal implementation completed!")
    print(f"Q-table shape: {Q_table.shape}")
    print(f"Non-zero Q-values: {np.count_nonzero(Q_table)}")
    print(f"Learned path: {learned_path}")
