import torch
import torch.nn as nn
import torch.nn.functional as F

# TOWER MODEL (Part B: Depth Focus)
# Strategy: Deep and narrow - many layers with fewer neurons
# Architecture: 784 -> 256x5 -> 128 -> 15 (~502K parameters - 5x fewer than Pancake!)

class TowerMLP(nn.Module):
    def __init__(self, input_size=784, num_classes=15, hidden_layers=None,
                 activation='relu', use_batch_norm=True, dropout=0.2):
        super(TowerMLP, self).__init__()
        
        # Default to 6 deep layers
        if hidden_layers is None:
            hidden_layers = [256, 256, 256, 256, 256, 128]
        
        self.activation_name = activation
        self.use_batch_norm = use_batch_norm
        self.dropout_rate = dropout
        
        # Build layers dynamically
        layers = []
        batch_norms = []  # Separate list for BatchNorm layers
        prev_size = input_size
        
        for hidden_size in hidden_layers:
            layers.append(nn.Linear(prev_size, hidden_size))
            
            # Batch Normalization: normalizes inputs to each layer
            # Formula: y = (x - mean) / sqrt(variance + eps), then y = gamma*y + beta
            # Prevents vanishing gradients in deep networks
            if use_batch_norm:
                batch_norms.append(nn.BatchNorm1d(hidden_size))
            
            prev_size = hidden_size
        
        self.hidden_layers = nn.ModuleList(layers)
        self.batch_norms = nn.ModuleList(batch_norms) if use_batch_norm else None
        
        # Lower dropout for deep network (0.2 vs Pancake's 0.3)
        # Deep networks have implicit regularization from depth
        self.dropout = nn.Dropout(dropout)
        
        self.output_layer = nn.Linear(prev_size, num_classes)
        
        self._init_weights()
    
    def _init_weights(self):
        # Proper initialization is CRITICAL for deep networks
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.kaiming_normal_(module.weight, mode='fan_in', nonlinearity='relu')
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)
            elif isinstance(module, nn.BatchNorm1d):
                # BatchNorm: initialize scale (gamma) to 1, shift (beta) to 0
                # Start with identity transformation, let network learn adjustments
                nn.init.constant_(module.weight, 1)
                nn.init.constant_(module.bias, 0)
    
    def _get_activation(self):
        if self.activation_name == 'relu':
            return F.relu
        elif self.activation_name == 'leaky_relu':
            return F.leaky_relu
        elif self.activation_name == 'gelu':
            return F.gelu
        else:
            return F.relu
    
    def forward(self, x):
        # Forward pass: Input -> [Linear -> BatchNorm -> ReLU -> Dropout] x 6 -> Output
        
        x = x.view(-1, 784)  # Flatten input
        
        activation_fn = self._get_activation()
        
        # Pass through each hidden layer (enumerate gives us index for BatchNorm)
        for i, layer in enumerate(self.hidden_layers):
            x = layer(x)  # 1. Linear transformation
            
            # 2. Batch Normalization (if enabled) - normalizes BEFORE activation
            # This keeps inputs to activation in a good range
            if self.use_batch_norm and self.batch_norms is not None:
                x = self.batch_norms[i](x)
            
            x = activation_fn(x)  # 3. Non-linear activation
            x = self.dropout(x)   # 4. Dropout regularization
        
        # Output layer (no activation - raw logits for CrossEntropyLoss)
        x = self.output_layer(x)
        
        return x
