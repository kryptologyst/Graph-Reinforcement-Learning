#!/usr/bin/env python3
"""Setup script for Graph Reinforcement Learning project."""

import subprocess
import sys
import os
from pathlib import Path


def run_command(command, description):
    """Run a command and handle errors."""
    print(f"Running: {description}")
    try:
        result = subprocess.run(command, shell=True, check=True, capture_output=True, text=True)
        print(f"✓ {description} completed successfully")
        return True
    except subprocess.CalledProcessError as e:
        print(f"✗ {description} failed: {e}")
        print(f"Error output: {e.stderr}")
        return False


def check_python_version():
    """Check Python version."""
    version = sys.version_info
    if version.major < 3 or (version.major == 3 and version.minor < 10):
        print("✗ Python 3.10+ is required")
        return False
    print(f"✓ Python {version.major}.{version.minor}.{version.micro} detected")
    return True


def install_dependencies():
    """Install project dependencies."""
    print("Installing dependencies...")
    
    # Check if requirements.txt exists
    if not Path("requirements.txt").exists():
        print("✗ requirements.txt not found")
        return False
    
    # Install dependencies
    return run_command("pip install -r requirements.txt", "Installing Python packages")


def create_directories():
    """Create necessary directories."""
    print("Creating project directories...")
    
    directories = [
        "assets/models",
        "assets/plots",
        "logs",
        "data/raw",
        "data/processed"
    ]
    
    for directory in directories:
        Path(directory).mkdir(parents=True, exist_ok=True)
        print(f"✓ Created directory: {directory}")
    
    return True


def run_tests():
    """Run project tests."""
    print("Running tests...")
    return run_command("python -m pytest tests/ -v", "Running unit tests")


def verify_installation():
    """Verify installation by importing key modules."""
    print("Verifying installation...")
    
    try:
        import torch
        print(f"✓ PyTorch {torch.__version__}")
        
        import torch_geometric
        print(f"✓ PyTorch Geometric {torch_geometric.__version__}")
        
        import networkx
        print(f"✓ NetworkX {networkx.__version__}")
        
        import streamlit
        print(f"✓ Streamlit {streamlit.__version__}")
        
        import numpy
        print(f"✓ NumPy {numpy.__version__}")
        
        return True
    except ImportError as e:
        print(f"✗ Import error: {e}")
        return False


def main():
    """Main setup function."""
    print("=" * 60)
    print("GRAPH REINFORCEMENT LEARNING - SETUP SCRIPT")
    print("=" * 60)
    
    # Check Python version
    if not check_python_version():
        sys.exit(1)
    
    # Create directories
    if not create_directories():
        print("Failed to create directories")
        sys.exit(1)
    
    # Install dependencies
    if not install_dependencies():
        print("Failed to install dependencies")
        sys.exit(1)
    
    # Verify installation
    if not verify_installation():
        print("Installation verification failed")
        sys.exit(1)
    
    # Run tests
    print("\nRunning tests...")
    if not run_tests():
        print("Some tests failed, but installation is complete")
    
    print("\n" + "=" * 60)
    print("SETUP COMPLETED SUCCESSFULLY!")
    print("=" * 60)
    
    print("\nNext steps:")
    print("1. Run the demo: python scripts/demo_modern.py")
    print("2. Launch interactive demo: streamlit run demo/app.py")
    print("3. Train a model: python src/train/trainer.py")
    print("4. Read the documentation: README.md")
    
    print("\nProject structure:")
    print("├── src/           # Source code")
    print("├── configs/       # Configuration files")
    print("├── demo/          # Interactive demo")
    print("├── tests/         # Unit tests")
    print("├── scripts/       # Utility scripts")
    print("├── assets/        # Model checkpoints and plots")
    print("└── README.md      # Documentation")


if __name__ == "__main__":
    main()
