"""Graph Neural Network models for reinforcement learning."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, GATConv, GINConv, global_mean_pool, global_max_pool
from torch_geometric.data import Data, Batch
from typing import Optional, Tuple, Dict, Any


class GCNLayer(nn.Module):
    """Graph Convolutional Network layer."""
    
    def __init__(self, in_channels: int, out_channels: int, dropout: float = 0.1):
        """Initialize GCN layer.
        
        Args:
            in_channels: Input feature dimension
            out_channels: Output feature dimension
            dropout: Dropout rate
        """
        super().__init__()
        self.conv = GCNConv(in_channels, out_channels)
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(out_channels)
        
    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        """Forward pass.
        
        Args:
            x: Node features
            edge_index: Edge connectivity
            
        Returns:
            Updated node features
        """
        x = self.conv(x, edge_index)
        x = self.norm(x)
        x = F.relu(x)
        x = self.dropout(x)
        return x


class GATLayer(nn.Module):
    """Graph Attention Network layer."""
    
    def __init__(
        self, 
        in_channels: int, 
        out_channels: int, 
        heads: int = 4,
        dropout: float = 0.1
    ):
        """Initialize GAT layer.
        
        Args:
            in_channels: Input feature dimension
            out_channels: Output feature dimension
            heads: Number of attention heads
            dropout: Dropout rate
        """
        super().__init__()
        self.conv = GATConv(in_channels, out_channels, heads=heads, dropout=dropout)
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(out_channels * heads)
        
    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        """Forward pass.
        
        Args:
            x: Node features
            edge_index: Edge connectivity
            
        Returns:
            Updated node features
        """
        x = self.conv(x, edge_index)
        x = self.norm(x)
        x = F.relu(x)
        x = self.dropout(x)
        return x


class GINLayer(nn.Module):
    """Graph Isomorphism Network layer."""
    
    def __init__(self, in_channels: int, out_channels: int, dropout: float = 0.1):
        """Initialize GIN layer.
        
        Args:
            in_channels: Input feature dimension
            out_channels: Output feature dimension
            dropout: Dropout rate
        """
        super().__init__()
        mlp = nn.Sequential(
            nn.Linear(in_channels, out_channels),
            nn.ReLU(),
            nn.Linear(out_channels, out_channels),
            nn.Dropout(dropout)
        )
        self.conv = GINConv(mlp)
        self.norm = nn.LayerNorm(out_channels)
        
    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        """Forward pass.
        
        Args:
            x: Node features
            edge_index: Edge connectivity
            
        Returns:
            Updated node features
        """
        x = self.conv(x, edge_index)
        x = self.norm(x)
        x = F.relu(x)
        return x


class GraphEncoder(nn.Module):
    """Graph encoder for extracting node representations."""
    
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        output_dim: int,
        num_layers: int = 2,
        layer_type: str = "gcn",
        dropout: float = 0.1,
        use_edge_features: bool = False
    ):
        """Initialize graph encoder.
        
        Args:
            input_dim: Input feature dimension
            hidden_dim: Hidden dimension
            output_dim: Output dimension
            num_layers: Number of GNN layers
            layer_type: Type of GNN layer ("gcn", "gat", "gin")
            dropout: Dropout rate
            use_edge_features: Whether to use edge features
        """
        super().__init__()
        self.num_layers = num_layers
        self.layer_type = layer_type
        self.use_edge_features = use_edge_features
        
        # Input projection
        self.input_proj = nn.Linear(input_dim, hidden_dim)
        
        # GNN layers
        self.layers = nn.ModuleList()
        for i in range(num_layers):
            if layer_type == "gcn":
                layer = GCNLayer(hidden_dim, hidden_dim, dropout)
            elif layer_type == "gat":
                layer = GATLayer(hidden_dim, hidden_dim // 4, heads=4, dropout=dropout)
            elif layer_type == "gin":
                layer = GINLayer(hidden_dim, hidden_dim, dropout)
            else:
                raise ValueError(f"Unknown layer type: {layer_type}")
            
            self.layers.append(layer)
        
        # Output projection
        self.output_proj = nn.Linear(hidden_dim, output_dim)
        
    def forward(
        self, 
        x: torch.Tensor, 
        edge_index: torch.Tensor,
        edge_features: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """Forward pass.
        
        Args:
            x: Node features
            edge_index: Edge connectivity
            edge_features: Optional edge features
            
        Returns:
            Node embeddings
        """
        x = self.input_proj(x)
        
        for layer in self.layers:
            x = layer(x, edge_index)
        
        x = self.output_proj(x)
        return x


class GraphQNetwork(nn.Module):
    """Graph-based Q-Network for reinforcement learning."""
    
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        num_actions: int,
        num_layers: int = 2,
        layer_type: str = "gcn",
        dropout: float = 0.1,
        use_edge_features: bool = False
    ):
        """Initialize Graph Q-Network.
        
        Args:
            input_dim: Input feature dimension
            hidden_dim: Hidden dimension
            num_actions: Number of possible actions
            num_layers: Number of GNN layers
            layer_type: Type of GNN layer
            dropout: Dropout rate
            use_edge_features: Whether to use edge features
        """
        super().__init__()
        self.num_actions = num_actions
        
        # Graph encoder
        self.graph_encoder = GraphEncoder(
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            output_dim=hidden_dim,
            num_layers=num_layers,
            layer_type=layer_type,
            dropout=dropout,
            use_edge_features=use_edge_features
        )
        
        # Q-value head
        self.q_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_actions)
        )
        
    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        current_node: torch.Tensor,
        edge_features: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """Forward pass.
        
        Args:
            x: Node features
            edge_index: Edge connectivity
            current_node: Current node index
            edge_features: Optional edge features
            
        Returns:
            Q-values for all actions
        """
        # Get node embeddings
        node_embeddings = self.graph_encoder(x, edge_index, edge_features)
        
        # Get embedding for current node
        current_embedding = node_embeddings[current_node]
        
        # Compute Q-values
        q_values = self.q_head(current_embedding)
        
        return q_values


class GraphPolicyNetwork(nn.Module):
    """Graph-based policy network for actor-critic methods."""
    
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        num_actions: int,
        num_layers: int = 2,
        layer_type: str = "gcn",
        dropout: float = 0.1,
        use_edge_features: bool = False
    ):
        """Initialize Graph Policy Network.
        
        Args:
            input_dim: Input feature dimension
            hidden_dim: Hidden dimension
            num_actions: Number of possible actions
            num_layers: Number of GNN layers
            layer_type: Type of GNN layer
            dropout: Dropout rate
            use_edge_features: Whether to use edge features
        """
        super().__init__()
        self.num_actions = num_actions
        
        # Shared graph encoder
        self.graph_encoder = GraphEncoder(
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            output_dim=hidden_dim,
            num_layers=num_layers,
            layer_type=layer_type,
            dropout=dropout,
            use_edge_features=use_edge_features
        )
        
        # Actor head (policy)
        self.actor_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_actions)
        )
        
        # Critic head (value function)
        self.critic_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1)
        )
        
    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        current_node: torch.Tensor,
        edge_features: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Forward pass.
        
        Args:
            x: Node features
            edge_index: Edge connectivity
            current_node: Current node index
            edge_features: Optional edge features
            
        Returns:
            Tuple of (action_logits, state_value)
        """
        # Get node embeddings
        node_embeddings = self.graph_encoder(x, edge_index, edge_features)
        
        # Get embedding for current node
        current_embedding = node_embeddings[current_node]
        
        # Compute action logits and state value
        action_logits = self.actor_head(current_embedding)
        state_value = self.critic_head(current_embedding)
        
        return action_logits, state_value
    
    def get_action_and_value(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        current_node: torch.Tensor,
        valid_actions: torch.Tensor,
        edge_features: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Get action, log probability, and value.
        
        Args:
            x: Node features
            edge_index: Edge connectivity
            current_node: Current node index
            valid_actions: Valid action indices
            edge_features: Optional edge features
            
        Returns:
            Tuple of (action, log_prob, value)
        """
        action_logits, state_value = self.forward(x, edge_index, current_node, edge_features)
        
        # Mask invalid actions
        masked_logits = action_logits.clone()
        masked_logits[~valid_actions] = float('-inf')
        
        # Sample action
        action_probs = F.softmax(masked_logits, dim=-1)
        action = torch.multinomial(action_probs, 1)
        
        # Compute log probability
        log_prob = F.log_softmax(masked_logits, dim=-1)[action]
        
        return action, log_prob, state_value
