import torch
import torch.nn as nn
import torch.nn.functional as F

# PANCAKE MODEL (Part A: Width Focus)
# Strategy: Wide and shallow - few layers with many neurons
# Architecture: 784 -> 1536 -> 768 -> 15 (~2.4M parameters)

class PancakeMLP(nn.Module):
    def __init__(self, input_size=784, num_classes=15, hidden_layers=None, 
                 activation='relu', dropout=0.3):
        super(PancakeMLP, self).__init__()
        
        # Default to wide layers if not specified
        if hidden_layers is None:
            hidden_layers = [2048, 1024]
        
        self.activation_name = activation
        self.dropout_rate = dropout
        
        # Build hidden layers dynamically (allows easy experimentation)
        layers = []
        prev_size = input_size
        
        for hidden_size in hidden_layers:
            layers.append(nn.Linear(prev_size, hidden_size))  # Linear: y = Wx + b
            prev_size = hidden_size
        
        # ModuleList ensures parameters are tracked for training
        self.hidden_layers = nn.ModuleList(layers)
        
        # Dropout: randomly zeros neurons during training to prevent overfitting
        self.dropout = nn.Dropout(dropout)
        
        # Output layer: maps to 15 classes
        self.output_layer = nn.Linear(prev_size, num_classes)
        
        # Initialize weights properly (crucial for training)
        self._init_weights()
    
    def _init_weights(self):
        # Kaiming (He) initialization for ReLU networks
        # Formula: weights ~ N(0, sqrt(2/fan_in))
        # Why? Prevents vanishing/exploding gradients at start
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.kaiming_normal_(module.weight, mode='fan_in', nonlinearity='relu')
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)  # Biases start at zero
    
    def _get_activation(self):
        # Return activation function based on name
        # ReLU: f(x) = max(0, x) - simple, effective, prevents vanishing gradients
        if self.activation_name == 'relu':
            return F.relu
        elif self.activation_name == 'leaky_relu':
            return F.leaky_relu  # Prevents "dead neurons"
        elif self.activation_name == 'gelu':
            return F.gelu  # Smoother version of ReLU
        else:
            return F.relu
    
    def forward(self, x):
        # Forward pass: Input -> Hidden1 -> ReLU -> Dropout -> Hidden2 -> ReLU -> Dropout -> Output
        
        # Flatten input to (batch_size, 784) - Linear layers expect 1D vectors
        x = x.view(-1, 784)
        
        activation_fn = self._get_activation()
        
        # Pass through each hidden layer
        for layer in self.hidden_layers:
            x = layer(x)           # Linear transformation
            x = activation_fn(x)   # Non-linearity (crucial - without it, stacking layers = single layer!)
            x = self.dropout(x)    # Regularization (only active during training)
        
        # Output layer: no activation (CrossEntropyLoss expects raw logits)
        x = self.output_layer(x)
        
        return x
