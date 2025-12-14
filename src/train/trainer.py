"""Training script for Graph Reinforcement Learning."""

import os
import sys
import logging
import argparse
from typing import Dict, List, Any
import numpy as np
import torch
from tqdm import tqdm
import matplotlib.pyplot as plt

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from src.data.environment import GraphMazeEnvironment
from src.models.agents import QLearningAgent, DQNAgent, A2CAgent
from src.utils import set_seed, get_device, setup_logging, load_config, calculate_metrics, plot_training_curves


logger = logging.getLogger(__name__)


class GraphRLTrainer:
    """Trainer for Graph Reinforcement Learning agents."""
    
    def __init__(self, config_path: str):
        """Initialize trainer.
        
        Args:
            config_path: Path to configuration file
        """
        self.config = load_config(config_path)
        
        # Set random seed
        set_seed(self.config.seed)
        
        # Setup logging
        setup_logging(self.config.logging.log_level)
        
        # Get device
        self.device = get_device(self.config.device)
        
        # Create environment
        self.env = GraphMazeEnvironment(
            grid_size=self.config.environment.grid_size,
            goal_position=self.config.environment.goal_position,
            max_steps=self.config.environment.max_steps,
            reward_goal=self.config.environment.reward_goal,
            reward_step=self.config.environment.reward_step,
            reward_collision=self.config.environment.reward_collision,
            device=str(self.device)
        )
        
        # Initialize agent based on model type
        self.agent = self._create_agent()
        
        # Training metrics
        self.episode_rewards = []
        self.episode_lengths = []
        self.losses = []
        self.success_rates = []
        
    def _create_agent(self):
        """Create agent based on configuration."""
        model_type = self.config.model.type
        
        if model_type == "q_learning":
            return QLearningAgent(
                state_size=self.env.num_nodes,
                action_size=self.env.num_nodes,
                learning_rate=self.config.training.learning_rate,
                gamma=self.config.training.gamma,
                epsilon=self.config.training.epsilon_start,
                epsilon_decay=self.config.training.epsilon_decay,
                epsilon_min=self.config.training.epsilon_end
            )
        
        elif model_type in ["dqn", "gnn_dqn", "gat_dqn"]:
            layer_type = "gcn"
            if model_type == "gat_dqn":
                layer_type = "gat"
            
            return DQNAgent(
                input_dim=self.env.get_observation_space_size(),
                hidden_dim=self.config.model.hidden_dim,
                num_actions=self.env.get_action_space_size(),
                learning_rate=self.config.training.learning_rate,
                gamma=self.config.training.gamma,
                epsilon_start=self.config.training.epsilon_start,
                epsilon_end=self.config.training.epsilon_end,
                epsilon_decay=self.config.training.epsilon_decay,
                buffer_size=self.config.training.buffer_size,
                batch_size=self.config.training.batch_size,
                target_update_freq=self.config.training.target_update_freq,
                device=str(self.device),
                layer_type=layer_type
            )
        
        elif model_type == "a2c":
            return A2CAgent(
                input_dim=self.env.get_observation_space_size(),
                hidden_dim=self.config.model.hidden_dim,
                num_actions=self.env.get_action_space_size(),
                learning_rate=self.config.training.learning_rate,
                gamma=self.config.training.gamma,
                device=str(self.device)
            )
        
        else:
            raise ValueError(f"Unknown model type: {model_type}")
    
    def train(self) -> Dict[str, Any]:
        """Train the agent.
        
        Returns:
            Training results dictionary
        """
        logger.info(f"Starting training with {self.config.model.type} agent")
        logger.info(f"Environment: {self.config.environment.grid_size}x{self.config.environment.grid_size} grid")
        logger.info(f"Goal: Node {self.config.environment.goal_position}")
        
        best_success_rate = 0.0
        recent_successes = 0
        
        for episode in tqdm(range(self.config.training.num_episodes), desc="Training"):
            episode_reward, episode_length, success = self._run_episode()
            
            self.episode_rewards.append(episode_reward)
            self.episode_lengths.append(episode_length)
            
            if success:
                recent_successes += 1
            
            # Calculate success rate over last 100 episodes
            if episode >= 100:
                recent_success_rate = recent_successes / 100
                self.success_rates.append(recent_success_rate)
                recent_successes -= 1 if self.episode_rewards[episode - 100] > 0 else 0
            else:
                self.success_rates.append(recent_successes / (episode + 1))
            
            # Log progress
            if episode % self.config.evaluation.eval_frequency == 0:
                avg_reward = np.mean(self.episode_rewards[-self.config.evaluation.eval_frequency:])
                avg_length = np.mean(self.episode_lengths[-self.config.evaluation.eval_frequency:])
                current_success_rate = self.success_rates[-1]
                
                logger.info(f"Episode {episode}: Avg Reward={avg_reward:.2f}, "
                          f"Avg Length={avg_length:.1f}, Success Rate={current_success_rate:.3f}")
                
                # Save best model
                if current_success_rate > best_success_rate:
                    best_success_rate = current_success_rate
                    self._save_model(f"best_model_episode_{episode}.pt")
            
            # Save checkpoint
            if episode % self.config.evaluation.save_frequency == 0:
                self._save_model(f"checkpoint_episode_{episode}.pt")
        
        # Final evaluation
        final_metrics = self._evaluate()
        
        # Save final model
        self._save_model("final_model.pt")
        
        # Plot training curves
        if self.config.logging.save_plots:
            self._plot_training_curves()
        
        return final_metrics
    
    def _run_episode(self) -> tuple:
        """Run a single episode.
        
        Returns:
            Tuple of (episode_reward, episode_length, success)
        """
        state = self.env.reset()
        episode_reward = 0
        episode_length = 0
        
        while not self.env.is_terminal():
            valid_actions = self.env.get_valid_actions()
            
            if self.config.model.type == "q_learning":
                action = self.agent.act(state.current_node, valid_actions)
            else:
                action = self.agent.act(state, valid_actions)
            
            next_state, reward, done, info = self.env.step(action)
            
            # Store experience and learn
            if self.config.model.type == "q_learning":
                self.agent.learn(state.current_node, action, reward, next_state.current_node, done)
            elif self.config.model.type in ["dqn", "gnn_dqn", "gat_dqn"]:
                self.agent.store_experience(state, action, reward, next_state, done)
                if len(self.agent.replay_buffer) >= self.config.training.batch_size:
                    loss = self.agent.learn(self.agent.replay_buffer.buffer)
                    self.losses.append(loss)
            elif self.config.model.type == "a2c":
                if self.config.model.type == "a2c":
                    _, log_prob, value = self.agent.act(state, valid_actions)
                    self.agent.store_experience(state, action, reward, log_prob, value, done)
                
                # Learn every few steps
                if episode_length % 10 == 0:
                    losses = self.agent.learn()
                    if losses:
                        self.losses.append(losses.get("total_loss", 0.0))
            
            state = next_state
            episode_reward += reward
            episode_length += 1
        
        success = episode_reward > 0
        return episode_reward, episode_length, success
    
    def _evaluate(self, num_episodes: int = None) -> Dict[str, Any]:
        """Evaluate the trained agent.
        
        Args:
            num_episodes: Number of evaluation episodes
            
        Returns:
            Evaluation metrics
        """
        if num_episodes is None:
            num_episodes = self.config.evaluation.num_eval_episodes
        
        logger.info(f"Evaluating agent over {num_episodes} episodes")
        
        eval_rewards = []
        eval_lengths = []
        successes = 0
        
        for _ in range(num_episodes):
            state = self.env.reset()
            episode_reward = 0
            episode_length = 0
            
            while not self.env.is_terminal():
                valid_actions = self.env.get_valid_actions()
                
                if self.config.model.type == "q_learning":
                    action = self.agent.act(state.current_node, valid_actions)
                else:
                    action = self.agent.act(state, valid_actions)
                
                next_state, reward, done, info = self.env.step(action)
                state = next_state
                episode_reward += reward
                episode_length += 1
            
            eval_rewards.append(episode_reward)
            eval_lengths.append(episode_length)
            
            if episode_reward > 0:
                successes += 1
        
        success_rate = successes / num_episodes
        metrics = calculate_metrics(eval_rewards, eval_lengths, success_rate)
        
        logger.info(f"Evaluation Results:")
        logger.info(f"Success Rate: {success_rate:.3f}")
        logger.info(f"Mean Reward: {metrics['mean_reward']:.2f} ± {metrics['std_reward']:.2f}")
        logger.info(f"Mean Episode Length: {metrics['mean_episode_length']:.1f} ± {metrics['std_episode_length']:.1f}")
        
        return metrics
    
    def _save_model(self, filename: str) -> None:
        """Save model checkpoint.
        
        Args:
            filename: Model filename
        """
        os.makedirs("assets/models", exist_ok=True)
        model_path = os.path.join("assets/models", filename)
        
        if hasattr(self.agent, 'q_network'):
            torch.save(self.agent.q_network.state_dict(), model_path)
        elif hasattr(self.agent, 'policy_network'):
            torch.save(self.agent.policy_network.state_dict(), model_path)
        elif hasattr(self.agent, 'q_table'):
            np.save(model_path.replace('.pt', '.npy'), self.agent.q_table)
        
        logger.info(f"Model saved to {model_path}")
    
    def _plot_training_curves(self) -> None:
        """Plot and save training curves."""
        os.makedirs("assets/plots", exist_ok=True)
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # Episode rewards
        axes[0, 0].plot(self.episode_rewards)
        axes[0, 0].set_title("Episode Rewards")
        axes[0, 0].set_xlabel("Episode")
        axes[0, 0].set_ylabel("Reward")
        axes[0, 0].grid(True)
        
        # Episode lengths
        axes[0, 1].plot(self.episode_lengths)
        axes[0, 1].set_title("Episode Lengths")
        axes[0, 1].set_xlabel("Episode")
        axes[0, 1].set_ylabel("Length")
        axes[0, 1].grid(True)
        
        # Success rates
        axes[1, 0].plot(self.success_rates)
        axes[1, 0].set_title("Success Rate")
        axes[1, 0].set_xlabel("Episode")
        axes[1, 0].set_ylabel("Success Rate")
        axes[1, 0].grid(True)
        
        # Losses (if available)
        if self.losses:
            axes[1, 1].plot(self.losses)
            axes[1, 1].set_title("Training Loss")
            axes[1, 1].set_xlabel("Episode")
            axes[1, 1].set_ylabel("Loss")
            axes[1, 1].grid(True)
        else:
            axes[1, 1].text(0.5, 0.5, "No loss data available", 
                           ha='center', va='center', transform=axes[1, 1].transAxes)
        
        plt.tight_layout()
        plt.savefig("assets/plots/training_curves.png", dpi=300, bbox_inches='tight')
        plt.show()
        
        logger.info("Training curves saved to assets/plots/training_curves.png")


def main():
    """Main training function."""
    parser = argparse.ArgumentParser(description="Train Graph RL Agent")
    parser.add_argument("--config", type=str, default="configs/config.yaml",
                       help="Path to configuration file")
    parser.add_argument("--episodes", type=int, default=None,
                       help="Number of training episodes (overrides config)")
    
    args = parser.parse_args()
    
    # Create trainer
    trainer = GraphRLTrainer(args.config)
    
    # Override episodes if specified
    if args.episodes:
        trainer.config.training.num_episodes = args.episodes
    
    # Train agent
    results = trainer.train()
    
    logger.info("Training completed!")
    logger.info(f"Final results: {results}")


if __name__ == "__main__":
    main()
