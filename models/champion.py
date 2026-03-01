import torch
import torch.nn as nn
import torch.nn.functional as F

# CHAMPION MODEL (Part C)
# Combines insights from Pancake and Tower for optimal performance
# Strategy: Balance depth and width
# Architecture: 784 -> 512 -> 512 -> 256 -> 256 -> 128 -> 15 (~900K parameters)


class ChampionMLP(nn.Module):
    def __init__(self, input_size=784, num_classes=15, hidden_layers=None,
                 activation='gelu', use_batch_norm=True, dropout=0.4):
        super(ChampionMLP, self).__init__()
        
        # Default: progressive funnel architecture
        if hidden_layers is None:
            hidden_layers = [512, 512, 256, 256, 128]
        
        self.activation_name = activation
        self.use_batch_norm = use_batch_norm
        self.dropout_rate = dropout
        
        # Build layers with adaptive dropout
        layers = []
        batch_norms = []
        dropouts = []  # Separate dropout for each layer
        prev_size = input_size
        
        for i, hidden_size in enumerate(hidden_layers):
            layers.append(nn.Linear(prev_size, hidden_size))
            
            if use_batch_norm:
                batch_norms.append(nn.BatchNorm1d(hidden_size))
            
            # Adaptive dropout: reduce in final layer
            # Final layer is closest to output, needs to preserve more information
            dropout_rate = dropout if i < len(hidden_layers) - 1 else dropout * 0.5
            dropouts.append(nn.Dropout(dropout_rate))
            
            prev_size = hidden_size
        
        self.hidden_layers = nn.ModuleList(layers)
        self.batch_norms = nn.ModuleList(batch_norms) if use_batch_norm else None
        self.dropouts = nn.ModuleList(dropouts)
        
        self.output_layer = nn.Linear(prev_size, num_classes)
        
        self._init_weights()
    
    def _init_weights(self):
        # Different initialization for GELU vs ReLU
        # GELU is smoother, so Xavier initialization works better
        for module in self.modules():
            if isinstance(module, nn.Linear):
                if self.activation_name == 'gelu':
                    # Xavier (Glorot) initialization for GELU
                    # Formula: weights ~ N(0, sqrt(2/(fan_in + fan_out)))
                    nn.init.xavier_normal_(module.weight)
                else:
                    # Kaiming initialization for ReLU-like activations
                    nn.init.kaiming_normal_(module.weight, mode='fan_in', nonlinearity='relu')
                
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)
            
            elif isinstance(module, nn.BatchNorm1d):
                nn.init.constant_(module.weight, 1)
                nn.init.constant_(module.bias, 0)
    
    def _get_activation(self):
        # GELU (Gaussian Error Linear Unit): f(x) = x * Φ(x)
        # Smoother than ReLU, better gradients, no "dead neurons"
        if self.activation_name == 'relu':
            return F.relu
        elif self.activation_name == 'leaky_relu':
            return F.leaky_relu
        elif self.activation_name == 'gelu':
            return F.gelu
        else:
            return F.relu
    
    def forward(self, x):
        # Forward pass: Input -> [Linear -> BatchNorm -> GELU -> Dropout] x 5 -> Output
        # Progressive feature transformation:
        # Layer 1-2 (512): Learn diverse low-level features
        # Layer 3-4 (256): Combine into mid-level patterns  
        # Layer 5 (128): Abstract to high-level concepts
        # Output (15): Final classification
        
        x = x.view(-1, 784)  # Flatten to 1D
        
        activation_fn = self._get_activation()
        
        # Pass through hidden layers (each has its own dropout rate)
        for i, layer in enumerate(self.hidden_layers):
            x = layer(x)  # 1. Linear transformation
            
            # 2. Batch Normalization (stabilize and normalize)
            if self.use_batch_norm and self.batch_norms is not None:
                x = self.batch_norms[i](x)
            
            x = activation_fn(x)  # 3. GELU activation (smooth non-linearity)
            x = self.dropouts[i](x)  # 4. Adaptive dropout
        
        # Output layer: raw logits for CrossEntropyLoss
        x = self.output_layer(x)
        
        return x
