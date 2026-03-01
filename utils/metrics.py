import torch
import numpy as np
from sklearn.metrics import confusion_matrix, accuracy_score

# Evaluation metrics and utilities for model assessment


def count_parameters(model):
    # Count total trainable parameters in model
    # Example: Linear(784, 512) has 784*512 + 512 = 401,920 parameters
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def calculate_accuracy(outputs, labels):
    # Calculate classification accuracy from model outputs
    # outputs: raw logits (unnormalized scores), shape (batch_size, num_classes)
    # labels: true class indices, shape (batch_size,)
    # Returns: accuracy as float between 0 and 1
    
    # torch.max finds the class with highest score (dim=1 = along class dimension)
    _, predicted = torch.max(outputs, 1)
    
    # Count correct predictions
    correct = (predicted == labels).sum().item()
    total = labels.size(0)
    
    return correct / total


def get_predictions(model, data_loader, device):
    # Generate predictions for entire dataset
    # Works for both labeled (validation) and unlabeled (test) data
    # Returns: predictions array, labels array (or None if no labels)
    
    # Set model to evaluation mode
    # Disables dropout, uses running stats for BatchNorm
    model.eval()
    
    all_predictions = []
    all_labels = []
    
    # torch.no_grad(): don't compute gradients
    # only doing inference, not training
    # Saves memory and speeds up computation
    with torch.no_grad():
        for batch in data_loader:
            # Handle both labeled and unlabeled data
            if len(batch) == 2:
                images, labels = batch  # Training/validation data
                all_labels.extend(labels.numpy())
            else:
                images = batch  # Test data (no labels)
            
            images = images.to(device)  # Move to GPU/CPU
            outputs = model(images)     # Forward pass
            
            # Get predicted class (highest logit)
            _, predicted = torch.max(outputs, 1)
            
            # Move predictions back to CPU and convert to numpy
            all_predictions.extend(predicted.cpu().numpy())
    
    # Return predictions and labels (if available)
    if all_labels:
        return np.array(all_predictions), np.array(all_labels)
    return np.array(all_predictions), None


def compute_confusion_matrix(y_true, y_pred, num_classes=15):
    # Compute confusion matrix for multi-class classification
    cm = confusion_matrix(y_true, y_pred, labels=list(range(num_classes)))
    return cm


def find_most_confused_pairs(cm, class_names, top_k=2):
    # Find the top K most confused class pairs from confusion matrix
    # Returns: list of dictionaries with confusion information
    
    confused_pairs = []
    
    # Iterate through confusion matrix
    for i in range(len(cm)):
        for j in range(len(cm)):
            if i != j:  # Skip diagonal (correct predictions)
                confusion_count = cm[i][j]
                
                if confusion_count > 0:  # Only include actual confusions
                    confused_pairs.append({
                        'true_class': class_names[i],
                        'predicted_class': class_names[j],
                        'count': confusion_count,
                        'true_idx': i,
                        'pred_idx': j
                    })
    
    # Sort by confusion count (most confused first)
    confused_pairs.sort(key=lambda x: x['count'], reverse=True)
    
    # Return top K pairs 
    return confused_pairs[:top_k]
