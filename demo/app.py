"""Interactive demo for Graph Reinforcement Learning."""

import streamlit as st
import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import torch
import os
import sys

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from src.data.environment import GraphMazeEnvironment
from src.models.agents import QLearningAgent, DQNAgent, A2CAgent
from src.models.gnn_models import GraphQNetwork, GraphPolicyNetwork
from src.utils import set_seed, get_device, load_config


def create_interactive_graph(env: GraphMazeEnvironment, path: list = None) -> go.Figure:
    """Create interactive graph visualization."""
    G = env.graph
    
    # Get node positions
    pos = nx.spring_layout(G, k=1, iterations=50)
    
    # Extract coordinates
    x_coords = [pos[node][0] for node in G.nodes()]
    y_coords = [pos[node][1] for node in G.nodes()]
    
    # Create edge traces
    edge_x = []
    edge_y = []
    for edge in G.edges():
        x0, y0 = pos[edge[0]]
        x1, y1 = pos[edge[1]]
        edge_x.extend([x0, x1, None])
        edge_y.extend([y0, y1, None])
    
    # Create edge trace
    edge_trace = go.Scatter(
        x=edge_x, y=edge_y,
        line=dict(width=2, color='gray'),
        hoverinfo='none',
        mode='lines'
    )
    
    # Create node trace
    node_trace = go.Scatter(
        x=x_coords, y=y_coords,
        mode='markers+text',
        hoverinfo='text',
        text=[str(node) for node in G.nodes()],
        textposition="middle center",
        marker=dict(
            size=30,
            color='lightblue',
            line=dict(width=2, color='black')
        )
    )
    
    # Highlight current and goal nodes
    current_x, current_y = pos[env.current_node]
    goal_x, goal_y = pos[env.goal_position]
    
    current_trace = go.Scatter(
        x=[current_x], y=[current_y],
        mode='markers+text',
        text=['Current'],
        textposition="top center",
        marker=dict(size=40, color='red'),
        showlegend=False
    )
    
    goal_trace = go.Scatter(
        x=[goal_x], y=[goal_y],
        mode='markers+text',
        text=['Goal'],
        textposition="top center",
        marker=dict(size=40, color='green'),
        showlegend=False
    )
    
    # Highlight path if provided
    path_traces = []
    if path and len(path) > 1:
        path_x = []
        path_y = []
        for i in range(len(path) - 1):
            x0, y0 = pos[path[i]]
            x1, y1 = pos[path[i+1]]
            path_x.extend([x0, x1, None])
            path_y.extend([y0, y1, None])
        
        path_trace = go.Scatter(
            x=path_x, y=path_y,
            line=dict(width=4, color='red'),
            hoverinfo='none',
            mode='lines',
            name='Learned Path'
        )
        path_traces.append(path_trace)
    
    # Create figure
    fig = go.Figure(data=[edge_trace, node_trace, current_trace, goal_trace] + path_traces)
    
    fig.update_layout(
        title="Graph Maze Environment",
        titlefont_size=16,
        showlegend=True,
        hovermode='closest',
        margin=dict(b=20,l=5,r=5,t=40),
        annotations=[ dict(
            text="Red: Current Position, Green: Goal",
            showarrow=False,
            xref="paper", yref="paper",
            x=0.005, y=-0.002,
            xanchor='left', yanchor='bottom',
            font=dict(color="black", size=12)
        )],
        xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        yaxis=dict(showgrid=False, zeroline=False, showticklabels=False)
    )
    
    return fig


def main():
    """Main Streamlit application."""
    st.set_page_config(
        page_title="Graph Reinforcement Learning Demo",
        page_icon="🧠",
        layout="wide"
    )
    
    st.title("Graph Reinforcement Learning Demo")
    st.markdown("Interactive demonstration of RL agents learning to navigate graph environments")
    
    # Sidebar configuration
    st.sidebar.header("Configuration")
    
    # Environment settings
    st.sidebar.subheader("Environment")
    grid_size = st.sidebar.slider("Grid Size", 3, 8, 5)
    goal_position = st.sidebar.slider("Goal Position", 0, grid_size**2 - 1, grid_size**2 - 1)
    
    # Agent settings
    st.sidebar.subheader("Agent")
    agent_type = st.sidebar.selectbox(
        "Agent Type",
        ["Q-Learning", "DQN (GCN)", "DQN (GAT)", "A2C"]
    )
    
    # Training settings
    st.sidebar.subheader("Training")
    num_episodes = st.sidebar.slider("Number of Episodes", 100, 2000, 500)
    learning_rate = st.sidebar.slider("Learning Rate", 0.0001, 0.1, 0.001, format="%.4f")
    gamma = st.sidebar.slider("Discount Factor", 0.8, 0.99, 0.95, format="%.2f")
    
    # Initialize environment
    env = GraphMazeEnvironment(
        grid_size=grid_size,
        goal_position=goal_position,
        device="cpu"
    )
    
    # Initialize agent
    if agent_type == "Q-Learning":
        agent = QLearningAgent(
            state_size=env.num_nodes,
            action_size=env.num_nodes,
            learning_rate=learning_rate,
            gamma=gamma
        )
    elif agent_type == "DQN (GCN)":
        agent = DQNAgent(
            input_dim=env.get_observation_space_size(),
            hidden_dim=64,
            num_actions=env.get_action_space_size(),
            learning_rate=learning_rate,
            gamma=gamma,
            device="cpu",
            layer_type="gcn"
        )
    elif agent_type == "DQN (GAT)":
        agent = DQNAgent(
            input_dim=env.get_observation_space_size(),
            hidden_dim=64,
            num_actions=env.get_action_space_size(),
            learning_rate=learning_rate,
            gamma=gamma,
            device="cpu",
            layer_type="gat"
        )
    elif agent_type == "A2C":
        agent = A2CAgent(
            input_dim=env.get_observation_space_size(),
            hidden_dim=64,
            num_actions=env.get_action_space_size(),
            learning_rate=learning_rate,
            gamma=gamma,
            device="cpu"
        )
    
    # Main content area
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.subheader("Environment Visualization")
        
        # Create initial graph
        fig = create_interactive_graph(env)
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        st.subheader("Training Controls")
        
        if st.button("Start Training", type="primary"):
            # Training progress bar
            progress_bar = st.progress(0)
            status_text = st.empty()
            
            # Training metrics
            episode_rewards = []
            episode_lengths = []
            success_rates = []
            
            for episode in range(num_episodes):
                # Run episode
                state = env.reset()
                episode_reward = 0
                episode_length = 0
                
                while not env.is_terminal():
                    valid_actions = env.get_valid_actions()
                    
                    if agent_type == "Q-Learning":
                        action = agent.act(state.current_node, valid_actions)
                    else:
                        action = agent.act(state, valid_actions)
                    
                    next_state, reward, done, info = env.step(action)
                    
                    # Learn
                    if agent_type == "Q-Learning":
                        agent.learn(state.current_node, action, reward, next_state.current_node, done)
                    elif agent_type in ["DQN (GCN)", "DQN (GAT)"]:
                        agent.store_experience(state, action, reward, next_state, done)
                        if len(agent.replay_buffer) >= 32:
                            agent.learn(agent.replay_buffer.buffer)
                    elif agent_type == "A2C":
                        _, log_prob, value = agent.act(state, valid_actions)
                        agent.store_experience(state, action, reward, log_prob, value, done)
                        if episode_length % 10 == 0:
                            agent.learn()
                    
                    state = next_state
                    episode_reward += reward
                    episode_length += 1
                
                episode_rewards.append(episode_reward)
                episode_lengths.append(episode_length)
                
                # Calculate success rate
                recent_successes = sum(1 for r in episode_rewards[-100:] if r > 0)
                success_rate = recent_successes / min(100, len(episode_rewards))
                success_rates.append(success_rate)
                
                # Update progress
                progress = (episode + 1) / num_episodes
                progress_bar.progress(progress)
                status_text.text(f"Episode {episode + 1}/{num_episodes} - "
                               f"Reward: {episode_reward:.2f}, "
                               f"Success Rate: {success_rate:.3f}")
            
            st.success("Training completed!")
            
            # Store training results in session state
            st.session_state.training_results = {
                'episode_rewards': episode_rewards,
                'episode_lengths': episode_lengths,
                'success_rates': success_rates,
                'agent': agent,
                'env': env
            }
    
    # Display training results
    if 'training_results' in st.session_state:
        st.subheader("Training Results")
        
        results = st.session_state.training_results
        agent = results['agent']
        env = results['env']
        
        # Metrics summary
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("Final Success Rate", f"{results['success_rates'][-1]:.3f}")
        
        with col2:
            st.metric("Mean Reward", f"{np.mean(results['episode_rewards'][-100:]):.2f}")
        
        with col3:
            st.metric("Mean Episode Length", f"{np.mean(results['episode_lengths'][-100:]):.1f}")
        
        with col4:
            st.metric("Total Episodes", len(results['episode_rewards']))
        
        # Training curves
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=("Episode Rewards", "Episode Lengths", "Success Rate", "Q-Values (if Q-Learning)"),
            specs=[[{"secondary_y": False}, {"secondary_y": False}],
                   [{"secondary_y": False}, {"secondary_y": False}]]
        )
        
        # Episode rewards
        fig.add_trace(
            go.Scatter(y=results['episode_rewards'], mode='lines', name='Rewards'),
            row=1, col=1
        )
        
        # Episode lengths
        fig.add_trace(
            go.Scatter(y=results['episode_lengths'], mode='lines', name='Lengths'),
            row=1, col=2
        )
        
        # Success rates
        fig.add_trace(
            go.Scatter(y=results['success_rates'], mode='lines', name='Success Rate'),
            row=2, col=1
        )
        
        # Q-values for Q-Learning
        if agent_type == "Q-Learning":
            q_values = agent.q_table.flatten()
            fig.add_trace(
                go.Histogram(x=q_values, name='Q-Values'),
                row=2, col=2
            )
        
        fig.update_layout(height=600, showlegend=False)
        st.plotly_chart(fig, use_container_width=True)
        
        # Test learned policy
        st.subheader("Test Learned Policy")
        
        if st.button("Run Test Episode"):
            state = env.reset()
            path = [state.current_node]
            
            while not env.is_terminal():
                valid_actions = env.get_valid_actions()
                
                if agent_type == "Q-Learning":
                    action = agent.act(state.current_node, valid_actions)
                else:
                    action = agent.act(state, valid_actions)
                
                next_state, reward, done, info = env.step(action)
                path.append(next_state.current_node)
                state = next_state
            
            # Display path
            st.write(f"Test episode completed! Path: {path}")
            st.write(f"Total reward: {env.episode_reward:.2f}")
            st.write(f"Episode length: {len(path) - 1}")
            
            # Visualize path
            fig = create_interactive_graph(env, path)
            st.plotly_chart(fig, use_container_width=True)
    
    # Information section
    st.sidebar.subheader("About")
    st.sidebar.markdown("""
    This demo showcases different RL algorithms learning to navigate graph environments:
    
    - **Q-Learning**: Traditional tabular method
    - **DQN**: Deep Q-Network with Graph Convolutional Networks
    - **DQN (GAT)**: Deep Q-Network with Graph Attention Networks
    - **A2C**: Actor-Critic with Graph Neural Networks
    
    The agent learns to find the shortest path from the start node (0) to the goal node.
    """)


if __name__ == "__main__":
    main()
