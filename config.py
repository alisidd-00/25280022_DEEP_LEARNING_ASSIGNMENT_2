import torch
import os

# Configuration class - centralizes all hyperparameters and paths
class Config:
    def __init__(self):
        # Use GPU if available, otherwise CPU
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Data paths - where to find training and test data
        self.data_dir = 'processed_data'
        self.train_file = os.path.join(self.data_dir, 'quickdraw_train.npz')  # 60,000 samples
        self.test_file = os.path.join(self.data_dir, 'quickdraw_test.npz')    # 15,000 samples (unlabeled)
        
        # Output directories for saving models and results
        self.checkpoint_dir = 'checkpoints'  # Trained model weights (.pth files)
        self.results_dir = 'results'         # Plots, predictions, comparison tables
        
        # Dataset properties
        self.input_size = 784      # 28x28 images flattened to 1D (28*28=784)
        self.num_classes = 15      # 15 doodle categories (apple, basketball, pizza, etc.)
        
        # Data splitting - 80% train, 20% validation
        self.train_val_split = 0.8  # Standard split for enough training data + reliable validation
        self.random_seed = 42       # For reproducible splits across runs
        
        # Training hyperparameters
        self.batch_size = 128  # Process 128 samples before updating weights (balance: stability vs speed)
        self.num_workers = 0   # No parallel data loading (avoids Windows multiprocessing issues)
        
        # Epoch settings
        self.max_epochs = 40              # Assignment constraint - maximum 40 epochs
        self.early_stopping_patience = 10  # Stop if no improvement for 10 epochs (prevents overfitting)
        
        # Optimizer settings
        self.learning_rate = 0.001  # Step size for gradient descent (0.001 is standard for Adam)
        self.weight_decay = 1e-4    # L2 regularization - penalizes large weights to prevent overfitting
        
        # PANCAKE MODEL (Part A: Width Focus)
        # Strategy: Wide and shallow - test if memorization power works
        # Architecture: 784 -> 1536 -> 768 -> 15 (~2.4M parameters)
        self.pancake_config = {
            'hidden_layers': [1536, 768],  # Two wide layers for high memorization capacity
            'activation': 'relu',           # Standard activation function
            'dropout': 0.3                  # Moderate dropout (though still overfits)
        }
        
        # TOWER MODEL (Part B: Depth Focus)
        # Strategy: Deep and narrow - test hierarchical feature learning
        # Architecture: 784 -> 256x5 -> 128 -> 15 (~502K parameters - 5x fewer than Pancake!)
        self.tower_config = {
            'hidden_layers': [256, 256, 256, 256, 256, 128],  # 6 deep layers for hierarchy
            'activation': 'relu',
            'use_batch_norm': True,  # CRITICAL - prevents vanishing gradients in deep network
            'dropout': 0.2           # Lower dropout (deep networks have implicit regularization)
        }
        
        # CHAMPION MODEL (Part C: Best for Leaderboard)
        # Strategy: Balance depth and width for optimal performance
        # Architecture: 784 -> 512 -> 512 -> 256 -> 256 -> 128 -> 15 (~900K parameters)
        self.champion_config = {
            'hidden_layers': [512, 512, 256, 256, 128],  # Progressive funnel: wide -> narrow
            'activation': 'gelu',        # Smoother than ReLU, better gradients
            'use_batch_norm': True,      # Stabilizes training
            'dropout': 0.4               # Aggressive dropout (learned from Pancake's overfitting)
        }

# Global config instance for easy access across all modules
config = Config()
