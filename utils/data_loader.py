import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, random_split
from config import config

#  Dataset for Quick Draw doodles
class QuickDrawDataset(Dataset):
    def __init__(self, images, labels=None):
        # Convert numpy arrays to PyTorch tensors (models expect tensors, not numpy)
        self.images = torch.FloatTensor(images)  # Images are continuous values (0.0 to 1.0)
        self.labels = torch.LongTensor(labels) if labels is not None else None  # Labels are integers (0-14)
        
    def __len__(self):
        # DataLoader uses this to know when to stop iteration
        return len(self.images)
    
    def __getitem__(self, idx):
        # Return sample at index idx
        # If labels exist (train/val): return (image, label)
        # If no labels (test): return just image
        image = self.images[idx]
        if self.labels is not None:
            label = self.labels[idx]
            return image, label
        return image


def get_data_loaders(batch_size=None, train_val_split=None, random_seed=None):
    # Load training data and create train/validation DataLoaders
    # Returns: train_loader, val_loader, class_names
    
    # Use config defaults if not specified
    if batch_size is None:
        batch_size = config.batch_size
    if train_val_split is None:
        train_val_split = config.train_val_split
    if random_seed is None:
        random_seed = config.random_seed
    
    # Load data from .npz file (compressed numpy format - efficient for large arrays)
    data = np.load(config.train_file)
    images = data['x_train']      # Shape: (60000, 784)
    labels = data['y_train']      # Shape: (60000,)
    class_names = data['class_names']  # 15 class names
    
    # Normalize pixel values from [0, 255] to [0, 1]
    # Neural networks train better with small input values
    images = images / 255.0
    
    # Create PyTorch dataset
    full_dataset = QuickDrawDataset(images, labels)
    
    # Calculate split sizes (e.g., 60,000 * 0.8 = 48,000 train, 12,000 val)
    total_size = len(full_dataset)
    train_size = int(train_val_split * total_size)
    val_size = total_size - train_size
    
    # Split dataset randomly but reproducibly
    torch.manual_seed(random_seed)
    train_dataset, val_dataset = random_split(
        full_dataset, 
        [train_size, val_size],
        generator=torch.Generator().manual_seed(random_seed)
    )
    
    # Create DataLoader for training
    # DataLoader benefits: automatic batching, shuffling, parallel loading
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,  # Process 128 samples at a time
        shuffle=True,           # Randomize order each epoch 
        num_workers=config.num_workers,  # Parallel loading
        pin_memory=True if config.device.type == 'cuda' else False  # Speed up GPU transfer
    )
    
    # Create DataLoader for validation
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,  # No need to shuffle validation (order doesn't matter)
        num_workers=config.num_workers,
        pin_memory=True if config.device.type == 'cuda' else False
    )
    
    return train_loader, val_loader, class_names


def load_test_data():
    # Load test data for inference 
    # Test data has no labels 
    # Returns: test_loader, images
    
    data = np.load(config.test_file)
    images = data['test_images']  # Shape: (15000, 784)
    
    # Normalize same as training data
    # must use same normalization
    images = images / 255.0
    
    # Create dataset without labels
    test_dataset = QuickDrawDataset(images)
    
    # Create DataLoader (shuffle=False to keep original order for submission)
    test_loader = DataLoader(
        test_dataset,
        batch_size=config.batch_size,
        shuffle=False,  # Keep order for leaderboard submission
        num_workers=config.num_workers,
        pin_memory=True if config.device.type == 'cuda' else False
    )
    
    return test_loader, images
