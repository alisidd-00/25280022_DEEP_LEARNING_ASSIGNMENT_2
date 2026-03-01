import torch
import torch.nn as nn
import torch.optim as optim
import os
import json
from tqdm import tqdm
from config import config
from utils.data_loader import get_data_loaders
from utils.metrics import count_parameters, calculate_accuracy

# Training pipeline with early stopping and checkpointing

class Trainer:
    def __init__(self, model, model_name, learning_rate=None, weight_decay=None, 
                 max_epochs=None, early_stopping_patience=None):
        # Move model to GPU/CPU
        self.model = model.to(config.device)
        self.model_name = model_name
        
        # Use provided hyperparameters or defaults from config
        self.learning_rate = learning_rate or config.learning_rate
        self.weight_decay = weight_decay or config.weight_decay
        self.max_epochs = max_epochs or config.max_epochs
        self.early_stopping_patience = early_stopping_patience or config.early_stopping_patience
        
        # Loss function: CrossEntropyLoss for multi-class classification
        self.criterion = nn.CrossEntropyLoss()
        
        # Optimizer: Adam (adaptive learning rate)
        # Works well out-of-the-box, adapts learning rate per parameter
        # weight_decay: L2 regularization (penalizes large weights)
        self.optimizer = optim.Adam(
            self.model.parameters(), 
            lr=self.learning_rate,
            weight_decay=self.weight_decay
        )
        
        # Load data
        self.train_loader, self.val_loader, self.class_names = get_data_loaders()
        
        # Training history: track metrics over time for plotting
        self.history = {
            'train_loss': [],
            'train_acc': [],
            'val_loss': [],
            'val_acc': [],
            'epochs': []
        }
        
        # Early stopping variables
        self.best_val_acc = 0.0  # Best validation accuracy seen so far
        self.best_epoch = 0      # Epoch where best accuracy was achieved
        self.epochs_without_improvement = 0  # Counter for early stopping
        
        # Create directories if they don't exist
        os.makedirs(config.checkpoint_dir, exist_ok=True)
        os.makedirs(config.results_dir, exist_ok=True)
    
    def train_epoch(self):
        # Train for one epoch (one pass through entire training set)
        # Returns: average loss and accuracy for this epoch
        
        # Set model to training mode (enables dropout, BatchNorm uses batch statistics)
        self.model.train()
        
        running_loss = 0.0
        correct = 0
        total = 0
        
        # tqdm: progress bar for user feedback
        pbar = tqdm(self.train_loader, desc='Training', leave=False)
        
        # Iterate through batches
        for images, labels in pbar:
            # Move data to device (GPU/CPU)
            images, labels = images.to(config.device), labels.to(config.device)
            
            # Zero gradients from previous iteration
            # Gradients accumulate by default in PyTorch
            self.optimizer.zero_grad()
            
            # Forward pass: compute predictions
            outputs = self.model(images)
            
            # Compute loss
            # CrossEntropyLoss = softmax + negative log likelihood
            loss = self.criterion(outputs, labels)
            
            # Backward pass: compute gradients
            # This calculates ∂loss/∂weights for all parameters
            loss.backward()
            
            # Gradient clipping: prevent exploding gradients
            # Why max_norm=1.0? Limits gradient magnitude to prevent instability
            # Especially important for deep networks
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            
            # Update weights: weights = weights - learning_rate * gradients
            # Adam optimizer adapts learning rate per parameter
            self.optimizer.step()
            
            # Track metrics for this batch
            running_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            
            # Update progress bar with current loss
            pbar.set_postfix({'loss': f'{loss.item():.4f}'})
        
        # Calculate average metrics for entire epoch
        epoch_loss = running_loss / len(self.train_loader)
        epoch_acc = correct / total
        
        return epoch_loss, epoch_acc
    
    def validate(self):
        # Validate model on validation set (one pass through validation data)
        # Returns: average validation loss and accuracy
        
        # Set model to evaluation mode
        # Disables dropout, BatchNorm uses running statistics
        self.model.eval()
        
        running_loss = 0.0
        correct = 0
        total = 0
        
        # torch.no_grad(): disable gradient computation
        #  not training, just evaluating - saves memory and speeds up
        with torch.no_grad():
            for images, labels in tqdm(self.val_loader, desc='Validation', leave=False):
                images, labels = images.to(config.device), labels.to(config.device)
                
                # Forward pass only (no backward pass during validation)
                outputs = self.model(images)
                loss = self.criterion(outputs, labels)
                
                # Track metrics
                running_loss += loss.item()
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
        
        # Calculate average metrics
        epoch_loss = running_loss / len(self.val_loader)
        epoch_acc = correct / total
        
        return epoch_loss, epoch_acc
    
    def save_checkpoint(self, epoch, is_best=False):
        # Save model checkpoint (weights, optimizer state, history)
        
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),      # Model weights
            'optimizer_state_dict': self.optimizer.state_dict(),  # Optimizer state
            'best_val_acc': self.best_val_acc,
            'history': self.history,
            'model_name': self.model_name,
            'class_names': self.class_names.tolist()
        }
        
        # Only save if this is the best model so far
        if is_best:
            path = os.path.join(config.checkpoint_dir, f'{self.model_name}_best.pth')
            torch.save(checkpoint, path)
            print(f'  → Checkpoint saved: {path}')
    
    def train(self):
        print(f'\n{"="*70}')
        print(f'TRAINING {self.model_name.upper()} MODEL')
        print(f'{"="*70}')
        print(f'\nModel Configuration:')
        print(f'  • Parameters: {count_parameters(self.model):,}')
        print(f'  • Device: {config.device}')
        print(f'  • Max epochs: {self.max_epochs}')
        print(f'  • Learning rate: {self.learning_rate}')
        print(f'  • Weight decay: {self.weight_decay}')
        print(f'  • Early stopping patience: {self.early_stopping_patience} epochs')
        print(f'\nTraining Strategy:')
        print(f'  • Optimizer: Adam (adaptive learning rate)')
        print(f'  • Loss: CrossEntropyLoss (for multi-class classification)')
        print(f'  • Gradient clipping: max_norm=1.0 (prevents exploding gradients)')
        print(f'  • Early stopping: stops if validation accuracy plateaus')
        print(f'\n{"="*70}\n')
        
        for epoch in range(1, self.max_epochs + 1):
            print(f'Epoch {epoch}/{self.max_epochs}')
            
            train_loss, train_acc = self.train_epoch()
            val_loss, val_acc = self.validate()
            
            self.history['train_loss'].append(train_loss)
            self.history['train_acc'].append(train_acc)
            self.history['val_loss'].append(val_loss)
            self.history['val_acc'].append(val_acc)
            self.history['epochs'].append(epoch)
            
            print(f'  Train → Loss: {train_loss:.4f}, Accuracy: {train_acc:.4f} ({train_acc*100:.2f}%)')
            print(f'  Val   → Loss: {val_loss:.4f}, Accuracy: {val_acc:.4f} ({val_acc*100:.2f}%)')
            
            if val_acc > self.best_val_acc:
                improvement = val_acc - self.best_val_acc
                self.best_val_acc = val_acc
                self.best_epoch = epoch
                self.epochs_without_improvement = 0
                self.save_checkpoint(epoch, is_best=True)
                print(f'  ✓ New best! Improved by {improvement:.4f} ({improvement*100:.2f}%)')
            else:
                self.epochs_without_improvement += 1
                print(f'  → No improvement for {self.epochs_without_improvement}/{self.early_stopping_patience} epochs')
            
            if self.epochs_without_improvement >= self.early_stopping_patience:
                print(f'\n{"="*70}')
                print(f'EARLY STOPPING TRIGGERED')
                print(f'{"="*70}')
                print(f'Reason: Validation accuracy has not improved for {self.early_stopping_patience} consecutive epochs')
                print(f'This prevents overfitting and saves training time')
                print(f'\nBest model: Epoch {self.best_epoch} with {self.best_val_acc:.4f} ({self.best_val_acc*100:.2f}%) accuracy')
                break
            
            print()
        
        self.save_history()
        
        print(f'\n{"="*70}')
        print(f'TRAINING COMPLETED')
        print(f'{"="*70}')
        print(f'Best validation accuracy: {self.best_val_acc:.4f} ({self.best_val_acc*100:.2f}%)')
        print(f'Achieved at epoch: {self.best_epoch}')
        print(f'Total epochs trained: {len(self.history["epochs"])}')
        print(f'{"="*70}\n')
        
        return self.history
    
    def save_history(self):
        # Save training history to JSON file
        history_path = os.path.join(config.results_dir, f'{self.model_name}_history.json')
        with open(history_path, 'w') as f:
            json.dump(self.history, f, indent=4)
        print(f'Training history saved to {history_path}')


def load_model_checkpoint(model, model_name):
    # Load trained model from checkpoint file
    
    checkpoint_path = os.path.join(config.checkpoint_dir, f'{model_name}_best.pth')
    
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f'Checkpoint not found: {checkpoint_path}')
    
    # Load checkpoint (map_location ensures it works on CPU even if trained on GPU)
    checkpoint = torch.load(checkpoint_path, map_location=config.device)
    
    # Restore model weights
    model.load_state_dict(checkpoint['model_state_dict'])
    
    print(f'Loaded checkpoint from {checkpoint_path}')
    print(f'Best validation accuracy: {checkpoint["best_val_acc"]:.4f}')
    
    return model, checkpoint


if __name__ == '__main__':
    from models import PancakeMLP, TowerMLP, ChampionMLP
    
    print('Select model to train:')
    print('1. Pancake MLP')
    print('2. Tower MLP')
    print('3. Champion MLP')
    
    choice = input('Enter choice (1-3): ')
    
    if choice == '1':
        model = PancakeMLP(
            hidden_layers=config.pancake_config['hidden_layers'],
            activation=config.pancake_config['activation'],
            dropout=config.pancake_config['dropout']
        )
        model_name = 'pancake'
    elif choice == '2':
        model = TowerMLP(
            hidden_layers=config.tower_config['hidden_layers'],
            activation=config.tower_config['activation'],
            use_batch_norm=config.tower_config['use_batch_norm'],
            dropout=config.tower_config['dropout']
        )
        model_name = 'tower'
    elif choice == '3':
        model = ChampionMLP(
            hidden_layers=config.champion_config['hidden_layers'],
            activation=config.champion_config['activation'],
            use_batch_norm=config.champion_config['use_batch_norm'],
            dropout=config.champion_config['dropout']
        )
        model_name = 'champion'
    else:
        print('Invalid choice')
        exit(1)
    
    trainer = Trainer(model, model_name)
    trainer.train()
