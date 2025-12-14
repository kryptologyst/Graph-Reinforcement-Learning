"""Unit tests for Graph Reinforcement Learning project."""

import pytest
import torch
import numpy as np
import sys
import os

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

from src.data.environment import GraphMazeEnvironment, GraphState
from src.models.gnn_models import GraphQNetwork, GraphPolicyNetwork, GraphEncoder
from src.models.agents import QLearningAgent, DQNAgent, A2CAgent
from src.utils import set_seed, get_device, calculate_metrics


class TestGraphMazeEnvironment:
    """Test cases for GraphMazeEnvironment."""
    
    def test_environment_initialization(self):
        """Test environment initialization."""
        env = GraphMazeEnvironment(grid_size=3, goal_position=8)
        assert env.grid_size == 3
        assert env.goal_position == 8
        assert env.num_nodes == 9
        assert env.current_node == 0
        assert env.step_count == 0
    
    def test_reset(self):
        """Test environment reset."""
        env = GraphMazeEnvironment(grid_size=3)
        state = env.reset()
        
        assert isinstance(state, GraphState)
        assert state.current_node == 0
        assert state.goal_node == env.goal_position
        assert state.step_count == 0
    
    def test_step(self):
        """Test environment step."""
        env = GraphMazeEnvironment(grid_size=3)
        state = env.reset()
        
        # Get valid actions
        valid_actions = env.get_valid_actions()
        assert len(valid_actions) > 0
        
        # Take a step
        action = valid_actions[0]
        next_state, reward, done, info = env.step(action)
        
        assert isinstance(next_state, GraphState)
        assert isinstance(reward, (int, float))
        assert isinstance(done, bool)
        assert isinstance(info, dict)
    
    def test_terminal_condition(self):
        """Test terminal condition."""
        env = GraphMazeEnvironment(grid_size=3, goal_position=8)
        state = env.reset()
        
        # Move to goal
        env.current_node = env.goal_position
        assert env.is_terminal()
        
        # Reset and test max steps
        env.reset()
        env.step_count = env.max_steps
        assert env.is_terminal()
    
    def test_node_features(self):
        """Test node feature creation."""
        env = GraphMazeEnvironment(grid_size=3)
        features = env.node_features
        
        assert features.shape[0] == env.num_nodes
        assert features.shape[1] == 4  # x, y, degree, is_goal
        assert torch.all(features[:, 3] >= 0)  # is_goal is binary


class TestGraphNeuralNetworks:
    """Test cases for Graph Neural Network models."""
    
    def test_graph_encoder(self):
        """Test GraphEncoder."""
        encoder = GraphEncoder(
            input_dim=4,
            hidden_dim=32,
            output_dim=16,
            num_layers=2,
            layer_type="gcn"
        )
        
        # Create dummy data
        x = torch.randn(10, 4)
        edge_index = torch.tensor([[0, 1, 2], [1, 2, 0]], dtype=torch.long)
        
        # Forward pass
        output = encoder(x, edge_index)
        assert output.shape == (10, 16)
    
    def test_graph_q_network(self):
        """Test GraphQNetwork."""
        q_net = GraphQNetwork(
            input_dim=4,
            hidden_dim=32,
            num_actions=10,
            layer_type="gcn"
        )
        
        # Create dummy data
        x = torch.randn(10, 4)
        edge_index = torch.tensor([[0, 1, 2], [1, 2, 0]], dtype=torch.long)
        current_node = torch.tensor([0])
        
        # Forward pass
        q_values = q_net(x, edge_index, current_node)
        assert q_values.shape == (1, 10)
    
    def test_graph_policy_network(self):
        """Test GraphPolicyNetwork."""
        policy_net = GraphPolicyNetwork(
            input_dim=4,
            hidden_dim=32,
            num_actions=10,
            layer_type="gcn"
        )
        
        # Create dummy data
        x = torch.randn(10, 4)
        edge_index = torch.tensor([[0, 1, 2], [1, 2, 0]], dtype=torch.long)
        current_node = torch.tensor([0])
        
        # Forward pass
        action_logits, state_value = policy_net(x, edge_index, current_node)
        assert action_logits.shape == (1, 10)
        assert state_value.shape == (1, 1)


class TestReinforcementLearningAgents:
    """Test cases for RL agents."""
    
    def test_q_learning_agent(self):
        """Test QLearningAgent."""
        agent = QLearningAgent(
            state_size=10,
            action_size=5,
            learning_rate=0.1,
            gamma=0.9
        )
        
        # Test action selection
        state = 0
        valid_actions = [1, 2, 3]
        action = agent.act(state, valid_actions)
        assert action in valid_actions
        
        # Test learning
        agent.learn(state, action, 1.0, 1, False)
        assert agent.q_table[state, action] != 0
    
    def test_dqn_agent(self):
        """Test DQNAgent."""
        agent = DQNAgent(
            input_dim=4,
            hidden_dim=32,
            num_actions=10,
            device="cpu"
        )
        
        # Create dummy state
        state = GraphState(
            node_features=torch.randn(10, 4),
            edge_index=torch.tensor([[0, 1], [1, 0]], dtype=torch.long),
            current_node=0,
            goal_node=9
        )
        
        # Test action selection
        valid_actions = [1, 2, 3]
        action = agent.act(state, valid_actions)
        assert action in valid_actions
    
    def test_a2c_agent(self):
        """Test A2CAgent."""
        agent = A2CAgent(
            input_dim=4,
            hidden_dim=32,
            num_actions=10,
            device="cpu"
        )
        
        # Create dummy state
        state = GraphState(
            node_features=torch.randn(10, 4),
            edge_index=torch.tensor([[0, 1], [1, 0]], dtype=torch.long),
            current_node=0,
            goal_node=9
        )
        
        # Test action selection
        valid_actions = [1, 2, 3]
        action, log_prob, value = agent.act(state, valid_actions)
        assert action in valid_actions
        assert isinstance(log_prob, float)
        assert isinstance(value, float)


class TestUtilities:
    """Test cases for utility functions."""
    
    def test_set_seed(self):
        """Test seed setting."""
        set_seed(42)
        
        # Test numpy
        np.random.seed(42)
        val1 = np.random.random()
        
        set_seed(42)
        val2 = np.random.random()
        assert val1 == val2
    
    def test_get_device(self):
        """Test device selection."""
        device = get_device("cpu")
        assert device.type == "cpu"
        
        device = get_device("auto")
        assert device.type in ["cpu", "cuda", "mps"]
    
    def test_calculate_metrics(self):
        """Test metrics calculation."""
        rewards = [1.0, 2.0, 3.0, 4.0, 5.0]
        episode_lengths = [5, 6, 7, 8, 9]
        success_rate = 0.8
        
        metrics = calculate_metrics(rewards, episode_lengths, success_rate)
        
        assert "mean_reward" in metrics
        assert "std_reward" in metrics
        assert "mean_episode_length" in metrics
        assert "success_rate" in metrics
        assert metrics["success_rate"] == success_rate


class TestIntegration:
    """Integration tests."""
    
    def test_training_loop(self):
        """Test basic training loop."""
        env = GraphMazeEnvironment(grid_size=3, goal_position=8)
        agent = QLearningAgent(
            state_size=env.num_nodes,
            action_size=env.num_nodes,
            learning_rate=0.1,
            gamma=0.9
        )
        
        # Run a few episodes
        for episode in range(5):
            state = env.reset()
            episode_reward = 0
            
            while not env.is_terminal():
                valid_actions = env.get_valid_actions()
                action = agent.act(state.current_node, valid_actions)
                next_state, reward, done, info = env.step(action)
                
                agent.learn(state.current_node, action, reward, 
                           next_state.current_node, done)
                
                state = next_state
                episode_reward += reward
        
        # Check that agent learned something
        assert np.sum(agent.q_table) != 0
    
    def test_dqn_training(self):
        """Test DQN training."""
        env = GraphMazeEnvironment(grid_size=3, goal_position=8, device="cpu")
        agent = DQNAgent(
            input_dim=env.get_observation_space_size(),
            hidden_dim=32,
            num_actions=env.get_action_space_size(),
            device="cpu",
            batch_size=4
        )
        
        # Run a few episodes
        for episode in range(5):
            state = env.reset()
            episode_reward = 0
            
            while not env.is_terminal():
                valid_actions = env.get_valid_actions()
                action = agent.act(state, valid_actions)
                next_state, reward, done, info = env.step(action)
                
                agent.store_experience(state, action, reward, next_state, done)
                
                if len(agent.replay_buffer) >= agent.batch_size:
                    loss = agent.learn(agent.replay_buffer.buffer)
                    assert isinstance(loss, float)
                
                state = next_state
                episode_reward += reward


if __name__ == "__main__":
    pytest.main([__file__])
