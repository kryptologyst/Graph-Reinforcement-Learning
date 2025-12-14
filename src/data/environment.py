"""Graph environment for reinforcement learning."""

import numpy as np
import networkx as nx
import torch
from typing import Dict, List, Tuple, Optional, Any
from dataclasses import dataclass


@dataclass
class GraphState:
    """State representation for graph environment."""
    node_features: torch.Tensor
    edge_index: torch.Tensor
    edge_features: Optional[torch.Tensor] = None
    current_node: int = 0
    goal_node: int = 0
    step_count: int = 0


class GraphMazeEnvironment:
    """Graph-based maze environment for reinforcement learning."""
    
    def __init__(
        self,
        grid_size: int = 5,
        goal_position: int = 24,
        max_steps: int = 100,
        reward_goal: float = 10.0,
        reward_step: float = -0.1,
        reward_collision: float = -1.0,
        device: str = "cpu"
    ):
        """Initialize the graph maze environment.
        
        Args:
            grid_size: Size of the grid (grid_size x grid_size)
            goal_position: Goal node position
            max_steps: Maximum steps per episode
            reward_goal: Reward for reaching goal
            reward_step: Reward for each step
            reward_collision: Reward for invalid moves
            device: Device for tensor operations
        """
        self.grid_size = grid_size
        self.goal_position = goal_position
        self.max_steps = max_steps
        self.reward_goal = reward_goal
        self.reward_step = reward_step
        self.reward_collision = reward_collision
        self.device = torch.device(device)
        
        # Create graph
        self.graph = self._create_graph()
        self.num_nodes = len(self.graph.nodes())
        self.num_edges = len(self.graph.edges())
        
        # Initialize state
        self.current_node = 0
        self.step_count = 0
        self.episode_reward = 0.0
        
        # Create node and edge features
        self.node_features = self._create_node_features()
        self.edge_features = self._create_edge_features()
        
    def _create_graph(self) -> nx.Graph:
        """Create a grid graph."""
        G = nx.grid_2d_graph(self.grid_size, self.grid_size)
        G = nx.convert_node_labels_to_integers(G)
        return G
    
    def _create_node_features(self) -> torch.Tensor:
        """Create node features (position, degree, etc.)."""
        features = []
        for node in self.graph.nodes():
            # Convert node ID to 2D coordinates
            x = node // self.grid_size
            y = node % self.grid_size
            
            # Node features: [x, y, degree, is_goal]
            degree = self.graph.degree(node)
            is_goal = 1.0 if node == self.goal_position else 0.0
            
            features.append([x, y, degree, is_goal])
        
        return torch.tensor(features, dtype=torch.float32, device=self.device)
    
    def _create_edge_features(self) -> torch.Tensor:
        """Create edge features (distance, direction, etc.)."""
        features = []
        edge_list = list(self.graph.edges())
        
        for edge in edge_list:
            src, dst = edge
            
            # Convert to 2D coordinates
            src_x, src_y = src // self.grid_size, src % self.grid_size
            dst_x, dst_y = dst // self.grid_size, dst % self.grid_size
            
            # Edge features: [distance, direction_x, direction_y]
            distance = np.sqrt((dst_x - src_x)**2 + (dst_y - src_y)**2)
            direction_x = dst_x - src_x
            direction_y = dst_y - src_y
            
            features.append([distance, direction_x, direction_y])
        
        return torch.tensor(features, dtype=torch.float32, device=self.device)
    
    def reset(self) -> GraphState:
        """Reset the environment to initial state."""
        self.current_node = 0
        self.step_count = 0
        self.episode_reward = 0.0
        
        return self.get_state()
    
    def get_state(self) -> GraphState:
        """Get current state representation."""
        edge_index = torch.tensor(
            list(self.graph.edges()), 
            dtype=torch.long, 
            device=self.device
        ).t().contiguous()
        
        return GraphState(
            node_features=self.node_features,
            edge_index=edge_index,
            edge_features=self.edge_features,
            current_node=self.current_node,
            goal_node=self.goal_position,
            step_count=self.step_count
        )
    
    def get_valid_actions(self) -> List[int]:
        """Get list of valid actions (neighboring nodes)."""
        return list(self.graph.neighbors(self.current_node))
    
    def step(self, action: int) -> Tuple[GraphState, float, bool, Dict[str, Any]]:
        """Take a step in the environment.
        
        Args:
            action: Next node to move to
            
        Returns:
            Tuple of (next_state, reward, done, info)
        """
        self.step_count += 1
        
        # Check if action is valid
        if action not in self.get_valid_actions():
            reward = self.reward_collision
            done = False
            info = {"invalid_action": True}
        else:
            self.current_node = action
            reward = self.reward_step
            
            # Check if goal reached
            if self.current_node == self.goal_position:
                reward = self.reward_goal
                done = True
                info = {"goal_reached": True}
            elif self.step_count >= self.max_steps:
                done = True
                info = {"max_steps_reached": True}
            else:
                done = False
                info = {"step_taken": True}
        
        self.episode_reward += reward
        
        return self.get_state(), reward, done, info
    
    def is_terminal(self) -> bool:
        """Check if current state is terminal."""
        return (self.current_node == self.goal_position or 
                self.step_count >= self.max_steps)
    
    def get_shortest_path_length(self, start: int, goal: int) -> int:
        """Get shortest path length between two nodes."""
        try:
            return nx.shortest_path_length(self.graph, start, goal)
        except nx.NetworkXNoPath:
            return float('inf')
    
    def render(self, path: Optional[List[int]] = None) -> None:
        """Render the environment."""
        import matplotlib.pyplot as plt
        
        pos = nx.spring_layout(self.graph, k=1, iterations=50)
        
        plt.figure(figsize=(8, 8))
        
        # Draw graph
        nx.draw(self.graph, pos, with_labels=True, node_color='lightgray', 
                node_size=500, font_size=10)
        
        # Highlight current node
        nx.draw_networkx_nodes(self.graph, pos, nodelist=[self.current_node], 
                               node_color='red', node_size=700)
        
        # Highlight goal node
        nx.draw_networkx_nodes(self.graph, pos, nodelist=[self.goal_position], 
                               node_color='green', node_size=700)
        
        # Draw path if provided
        if path:
            path_edges = [(path[i], path[i+1]) for i in range(len(path)-1)]
            nx.draw_networkx_edges(self.graph, pos, edgelist=path_edges, 
                                  edge_color='red', width=3)
        
        plt.title(f"Graph Maze - Step {self.step_count}, Node {self.current_node}")
        plt.show()
    
    def get_action_space_size(self) -> int:
        """Get the size of action space."""
        return self.num_nodes
    
    def get_observation_space_size(self) -> int:
        """Get the size of observation space."""
        return self.node_features.shape[1]
