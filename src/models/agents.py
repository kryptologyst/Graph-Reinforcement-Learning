"""Reinforcement Learning agents for graph environments."""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import random
from collections import deque, namedtuple
from typing import List, Tuple, Optional, Dict, Any
import logging

from ..data.environment import GraphState
from ..models.gnn_models import GraphQNetwork, GraphPolicyNetwork


logger = logging.getLogger(__name__)

# Experience tuple for replay buffer
Experience = namedtuple('Experience', ['state', 'action', 'reward', 'next_state', 'done'])


class ReplayBuffer:
    """Experience replay buffer for DQN."""
    
    def __init__(self, capacity: int):
        """Initialize replay buffer.
        
        Args:
            capacity: Maximum buffer size
        """
        self.buffer = deque(maxlen=capacity)
        
    def push(self, experience: Experience) -> None:
        """Add experience to buffer.
        
        Args:
            experience: Experience tuple
        """
        self.buffer.append(experience)
        
    def sample(self, batch_size: int) -> List[Experience]:
        """Sample batch of experiences.
        
        Args:
            batch_size: Number of experiences to sample
            
        Returns:
            List of sampled experiences
        """
        return random.sample(self.buffer, batch_size)
        
    def __len__(self) -> int:
        """Get buffer size."""
        return len(self.buffer)


class QLearningAgent:
    """Traditional Q-Learning agent."""
    
    def __init__(
        self,
        state_size: int,
        action_size: int,
        learning_rate: float = 0.1,
        gamma: float = 0.95,
        epsilon: float = 1.0,
        epsilon_decay: float = 0.995,
        epsilon_min: float = 0.01
    ):
        """Initialize Q-Learning agent.
        
        Args:
            state_size: Size of state space
            action_size: Size of action space
            learning_rate: Learning rate
            gamma: Discount factor
            epsilon: Exploration rate
            epsilon_decay: Epsilon decay rate
            epsilon_min: Minimum epsilon value
        """
        self.state_size = state_size
        self.action_size = action_size
        self.learning_rate = learning_rate
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_decay = epsilon_decay
        self.epsilon_min = epsilon_min
        
        # Q-table
        self.q_table = np.zeros((state_size, action_size))
        
    def act(self, state: int, valid_actions: List[int]) -> int:
        """Choose action using epsilon-greedy policy.
        
        Args:
            state: Current state
            valid_actions: List of valid actions
            
        Returns:
            Selected action
        """
        if random.random() < self.epsilon:
            return random.choice(valid_actions)
        else:
            # Choose best valid action
            valid_q_values = {action: self.q_table[state, action] for action in valid_actions}
            return max(valid_q_values, key=valid_q_values.get)
    
    def learn(self, state: int, action: int, reward: float, next_state: int, done: bool) -> None:
        """Update Q-table using Q-learning update rule.
        
        Args:
            state: Current state
            action: Action taken
            reward: Reward received
            next_state: Next state
            done: Whether episode is done
        """
        current_q = self.q_table[state, action]
        
        if done:
            target_q = reward
        else:
            target_q = reward + self.gamma * np.max(self.q_table[next_state])
        
        self.q_table[state, action] += self.learning_rate * (target_q - current_q)
        
        # Decay epsilon
        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay


class DQNAgent:
    """Deep Q-Network agent with graph neural networks."""
    
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        num_actions: int,
        learning_rate: float = 0.001,
        gamma: float = 0.95,
        epsilon_start: float = 1.0,
        epsilon_end: float = 0.01,
        epsilon_decay: float = 0.995,
        buffer_size: int = 10000,
        batch_size: int = 32,
        target_update_freq: int = 100,
        device: str = "cpu",
        layer_type: str = "gcn"
    ):
        """Initialize DQN agent.
        
        Args:
            input_dim: Input feature dimension
            hidden_dim: Hidden dimension
            num_actions: Number of possible actions
            learning_rate: Learning rate
            gamma: Discount factor
            epsilon_start: Starting exploration rate
            epsilon_end: Ending exploration rate
            epsilon_decay: Epsilon decay rate
            buffer_size: Replay buffer size
            batch_size: Training batch size
            target_update_freq: Target network update frequency
            device: Device for computation
            layer_type: Type of GNN layer
        """
        self.device = torch.device(device)
        self.num_actions = num_actions
        self.gamma = gamma
        self.epsilon = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay = epsilon_decay
        self.batch_size = batch_size
        self.target_update_freq = target_update_freq
        
        # Networks
        self.q_network = GraphQNetwork(
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            num_actions=num_actions,
            layer_type=layer_type
        ).to(self.device)
        
        self.target_network = GraphQNetwork(
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            num_actions=num_actions,
            layer_type=layer_type
        ).to(self.device)
        
        # Copy weights to target network
        self.target_network.load_state_dict(self.q_network.state_dict())
        
        # Optimizer
        self.optimizer = optim.Adam(self.q_network.parameters(), lr=learning_rate)
        
        # Replay buffer
        self.replay_buffer = ReplayBuffer(buffer_size)
        
        # Training step counter
        self.step_count = 0
        
    def act(self, state: GraphState, valid_actions: List[int]) -> int:
        """Choose action using epsilon-greedy policy.
        
        Args:
            state: Current graph state
            valid_actions: List of valid actions
            
        Returns:
            Selected action
        """
        if random.random() < self.epsilon:
            return random.choice(valid_actions)
        
        with torch.no_grad():
            q_values = self.q_network(
                state.node_features,
                state.edge_index,
                torch.tensor([state.current_node], device=self.device),
                state.edge_features
            )
            
            # Mask invalid actions
            masked_q_values = q_values.clone()
            for i in range(self.num_actions):
                if i not in valid_actions:
                    masked_q_values[0, i] = float('-inf')
            
            return masked_q_values.argmax().item()
    
    def learn(self, experiences: List[Experience]) -> float:
        """Update Q-network using batch of experiences.
        
        Args:
            experiences: List of experiences
            
        Returns:
            Loss value
        """
        if len(experiences) < self.batch_size:
            return 0.0
        
        # Sample batch
        batch = random.sample(experiences, self.batch_size)
        
        # Prepare batch data
        states = []
        actions = []
        rewards = []
        next_states = []
        dones = []
        
        for exp in batch:
            states.append(exp.state)
            actions.append(exp.action)
            rewards.append(exp.reward)
            next_states.append(exp.next_state)
            dones.append(exp.done)
        
        # Convert to tensors
        current_nodes = torch.tensor([s.current_node for s in states], device=self.device)
        next_nodes = torch.tensor([s.current_node for s in next_states], device=self.device)
        actions = torch.tensor(actions, device=self.device)
        rewards = torch.tensor(rewards, dtype=torch.float32, device=self.device)
        dones = torch.tensor(dones, dtype=torch.bool, device=self.device)
        
        # Use first state's graph structure (assuming same graph)
        node_features = states[0].node_features
        edge_index = states[0].edge_index
        edge_features = states[0].edge_features
        
        # Current Q-values
        current_q_values = self.q_network(node_features, edge_index, current_nodes, edge_features)
        current_q_values = current_q_values.gather(1, actions.unsqueeze(1))
        
        # Next Q-values from target network
        with torch.no_grad():
            next_q_values = self.target_network(node_features, edge_index, next_nodes, edge_features)
            next_q_values = next_q_values.max(1)[0]
            target_q_values = rewards + (self.gamma * next_q_values * ~dones)
        
        # Compute loss
        loss = nn.MSELoss()(current_q_values.squeeze(), target_q_values)
        
        # Optimize
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.q_network.parameters(), max_norm=1.0)
        self.optimizer.step()
        
        # Update target network
        self.step_count += 1
        if self.step_count % self.target_update_freq == 0:
            self.target_network.load_state_dict(self.q_network.state_dict())
        
        # Decay epsilon
        if self.epsilon > self.epsilon_end:
            self.epsilon *= self.epsilon_decay
        
        return loss.item()
    
    def store_experience(self, state: GraphState, action: int, reward: float, 
                        next_state: GraphState, done: bool) -> None:
        """Store experience in replay buffer.
        
        Args:
            state: Current state
            action: Action taken
            reward: Reward received
            next_state: Next state
            done: Whether episode is done
        """
        experience = Experience(state, action, reward, next_state, done)
        self.replay_buffer.push(experience)


class A2CAgent:
    """Actor-Critic agent with graph neural networks."""
    
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        num_actions: int,
        learning_rate: float = 0.001,
        gamma: float = 0.95,
        entropy_coef: float = 0.01,
        value_coef: float = 0.5,
        device: str = "cpu",
        layer_type: str = "gcn"
    ):
        """Initialize A2C agent.
        
        Args:
            input_dim: Input feature dimension
            hidden_dim: Hidden dimension
            num_actions: Number of possible actions
            learning_rate: Learning rate
            gamma: Discount factor
            entropy_coef: Entropy coefficient
            value_coef: Value loss coefficient
            device: Device for computation
            layer_type: Type of GNN layer
        """
        self.device = torch.device(device)
        self.num_actions = num_actions
        self.gamma = gamma
        self.entropy_coef = entropy_coef
        self.value_coef = value_coef
        
        # Policy network
        self.policy_network = GraphPolicyNetwork(
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            num_actions=num_actions,
            layer_type=layer_type
        ).to(self.device)
        
        # Optimizer
        self.optimizer = optim.Adam(self.policy_network.parameters(), lr=learning_rate)
        
        # Experience storage
        self.states = []
        self.actions = []
        self.rewards = []
        self.log_probs = []
        self.values = []
        self.dones = []
        
    def act(self, state: GraphState, valid_actions: List[int]) -> Tuple[int, float, float]:
        """Choose action using policy network.
        
        Args:
            state: Current graph state
            valid_actions: List of valid actions
            
        Returns:
            Tuple of (action, log_prob, value)
        """
        # Create valid actions mask
        valid_mask = torch.zeros(self.num_actions, dtype=torch.bool, device=self.device)
        for action in valid_actions:
            valid_mask[action] = True
        
        with torch.no_grad():
            action, log_prob, value = self.policy_network.get_action_and_value(
                state.node_features,
                state.edge_index,
                torch.tensor([state.current_node], device=self.device),
                valid_mask,
                state.edge_features
            )
        
        return action.item(), log_prob.item(), value.item()
    
    def store_experience(self, state: GraphState, action: int, reward: float, 
                        log_prob: float, value: float, done: bool) -> None:
        """Store experience for training.
        
        Args:
            state: Current state
            action: Action taken
            reward: Reward received
            log_prob: Log probability of action
            value: State value
            done: Whether episode is done
        """
        self.states.append(state)
        self.actions.append(action)
        self.rewards.append(reward)
        self.log_probs.append(log_prob)
        self.values.append(value)
        self.dones.append(done)
    
    def learn(self) -> Dict[str, float]:
        """Update policy network using stored experiences.
        
        Returns:
            Dictionary of loss values
        """
        if len(self.states) == 0:
            return {"policy_loss": 0.0, "value_loss": 0.0, "entropy_loss": 0.0}
        
        # Compute returns
        returns = []
        R = 0
        for reward, done in zip(reversed(self.rewards), reversed(self.dones)):
            R = reward + self.gamma * R * (not done)
            returns.insert(0, R)
        
        # Convert to tensors
        returns = torch.tensor(returns, dtype=torch.float32, device=self.device)
        values = torch.tensor(self.values, dtype=torch.float32, device=self.device)
        log_probs = torch.tensor(self.log_probs, dtype=torch.float32, device=self.device)
        
        # Compute advantages
        advantages = returns - values
        
        # Policy loss
        policy_loss = -(log_probs * advantages.detach()).mean()
        
        # Value loss
        value_loss = nn.MSELoss()(values, returns)
        
        # Entropy loss (for exploration)
        entropy_loss = -self.entropy_coef * log_probs.mean()
        
        # Total loss
        total_loss = policy_loss + self.value_coef * value_loss + entropy_loss
        
        # Optimize
        self.optimizer.zero_grad()
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.policy_network.parameters(), max_norm=1.0)
        self.optimizer.step()
        
        # Clear experiences
        self.states.clear()
        self.actions.clear()
        self.rewards.clear()
        self.log_probs.clear()
        self.values.clear()
        self.dones.clear()
        
        return {
            "policy_loss": policy_loss.item(),
            "value_loss": value_loss.item(),
            "entropy_loss": entropy_loss.item(),
            "total_loss": total_loss.item()
        }
