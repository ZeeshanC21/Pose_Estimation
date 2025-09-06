"""
Martinez-style baseline model for 3D human pose estimation.
Implements a fully-connected network with residual connections for 2D to 3D pose lifting.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Optional, List

class LinearBlock(nn.Module):
    """
    Linear block with batch normalization, activation, and dropout.
    """
    
    def __init__(self, in_features: int, out_features: int, 
                 use_bn: bool = True, activation: str = 'relu', 
                 dropout: float = 0.25):
        """
        Initialize linear block.
        
        Args:
            in_features: Input feature dimension
            out_features: Output feature dimension
            use_bn: Whether to use batch normalization
            activation: Activation function ('relu', 'leaky_relu', 'none')
            dropout: Dropout probability
        """
        super(LinearBlock, self).__init__()
        
        self.linear = nn.Linear(in_features, out_features)
        self.use_bn = use_bn
        
        if use_bn:
            self.bn = nn.BatchNorm1d(out_features)
        
        # Activation function
        if activation == 'relu':
            self.activation = nn.ReLU(inplace=True)
        elif activation == 'leaky_relu':
            self.activation = nn.LeakyReLU(0.2, inplace=True)
        elif activation == 'none':
            self.activation = None
        else:
            raise ValueError(f"Unknown activation: {activation}")
        
        # Dropout
        self.dropout = nn.Dropout(dropout) if dropout > 0 else None
        
        # Initialize weights
        self._init_weights()
    
    def _init_weights(self):
        """Initialize weights using Xavier/Kaiming initialization."""
        nn.init.kaiming_normal_(self.linear.weight, mode='fan_out')
        nn.init.constant_(self.linear.bias, 0)
    
    def forward(self, x):
        x = self.linear(x)
        
        if self.use_bn:
            x = self.bn(x)
        
        if self.activation is not None:
            x = self.activation(x)
        
        if self.dropout is not None:
            x = self.dropout(x)
        
        return x

class ResidualBlock(nn.Module):
    """
    Residual block with two linear layers and skip connection.
    """
    
    def __init__(self, features: int, use_bn: bool = True, 
                 activation: str = 'relu', dropout: float = 0.25):
        """
        Initialize residual block.
        
        Args:
            features: Number of features
            use_bn: Whether to use batch normalization
            activation: Activation function
            dropout: Dropout probability
        """
        super(ResidualBlock, self).__init__()
        
        self.block1 = LinearBlock(features, features, use_bn, activation, dropout)
        self.block2 = LinearBlock(features, features, use_bn, 'none', dropout)
        
        # Activation for residual output
        if activation == 'relu':
            self.activation = nn.ReLU(inplace=True)
        elif activation == 'leaky_relu':
            self.activation = nn.LeakyReLU(0.2, inplace=True)
        else:
            self.activation = None
    
    def forward(self, x):
        residual = x
        
        out = self.block1(x)
        out = self.block2(out)
        
        # Add residual connection
        out += residual
        
        if self.activation is not None:
            out = self.activation(out)
        
        return out

class MartinezModel(nn.Module):
    """
    Martinez-style model for 2D to 3D pose lifting.
    
    Architecture:
    - Input: 2D joint coordinates (flattened)
    - Several fully-connected layers with residual connections
    - Output: 3D joint coordinates (flattened)
    """
    
    def __init__(self, num_joints_2d: int = 32, num_joints_3d: int = 32,
                 hidden_dim: int = 1024, num_blocks: int = 4,
                 use_bn: bool = True, dropout: float = 0.25,
                 activation: str = 'relu'):
        """
        Initialize Martinez model.
        
        Args:
            num_joints_2d: Number of 2D joints
            num_joints_3d: Number of 3D joints
            hidden_dim: Hidden layer dimension
            num_blocks: Number of residual blocks
            use_bn: Whether to use batch normalization
            dropout: Dropout probability
            activation: Activation function
        """
        super(MartinezModel, self).__init__()
        
        self.num_joints_2d = num_joints_2d
        self.num_joints_3d = num_joints_3d
        self.input_dim = num_joints_2d * 2  # x, y coordinates
        self.output_dim = num_joints_3d * 3  # x, y, z coordinates
        
        # Input projection
        self.input_layer = LinearBlock(
            self.input_dim, hidden_dim, 
            use_bn, activation, dropout
        )
        
        # Residual blocks
        self.residual_blocks = nn.ModuleList([
            ResidualBlock(hidden_dim, use_bn, activation, dropout)
            for _ in range(num_blocks)
        ])
        
        # Output layer
        self.output_layer = nn.Linear(hidden_dim, self.output_dim)
        
        # Initialize output layer
        nn.init.xavier_normal_(self.output_layer.weight)
        nn.init.constant_(self.output_layer.bias, 0)
        
        print(f"Martinez Model initialized:")
        print(f"  Input dim: {self.input_dim} (2D joints: {num_joints_2d})")
        print(f"  Output dim: {self.output_dim} (3D joints: {num_joints_3d})")
        print(f"  Hidden dim: {hidden_dim}")
        print(f"  Residual blocks: {num_blocks}")
        print(f"  Total parameters: {self.count_parameters():,}")
    
    def count_parameters(self):
        """Count total number of trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
    
    def forward(self, x):
        """
        Forward pass.
        
        Args:
            x: Input 2D poses [batch_size, num_joints_2d * 2]
        
        Returns:
            3D poses [batch_size, num_joints_3d * 3]
        """
        # Input projection
        x = self.input_layer(x)
        
        # Residual blocks
        for block in self.residual_blocks:
            x = block(x)
        
        # Output projection
        x = self.output_layer(x)
        
        return x

class TemporalMartinezModel(nn.Module):
    """
    Temporal version of Martinez model for sequence-based pose lifting.
    Uses LSTM/GRU to capture temporal dependencies.
    """
    
    def __init__(self, num_joints_2d: int = 32, num_joints_3d: int = 32,
                 hidden_dim: int = 1024, num_blocks: int = 4,
                 temporal_dim: int = 256, rnn_type: str = 'gru',
                 sequence_length: int = 16, use_bn: bool = True, 
                 dropout: float = 0.25, activation: str = 'relu'):
        """
        Initialize Temporal Martinez model.
        
        Args:
            num_joints_2d: Number of 2D joints
            num_joints_3d: Number of 3D joints
            hidden_dim: Hidden layer dimension
            num_blocks: Number of residual blocks
            temporal_dim: RNN hidden dimension
            rnn_type: Type of RNN ('lstm', 'gru')
            sequence_length: Input sequence length
            use_bn: Whether to use batch normalization
            dropout: Dropout probability
            activation: Activation function
        """
        super(TemporalMartinezModel, self).__init__()
        
        self.num_joints_2d = num_joints_2d
        self.num_joints_3d = num_joints_3d
        self.input_dim = num_joints_2d * 2
        self.output_dim = num_joints_3d * 3
        self.sequence_length = sequence_length
        
        # 2D pose encoder (per frame)
        self.pose_encoder = nn.Sequential(
            LinearBlock(self.input_dim, hidden_dim, use_bn, activation, dropout),
            ResidualBlock(hidden_dim, use_bn, activation, dropout),
            ResidualBlock(hidden_dim, use_bn, activation, dropout)
        )
        
        # Temporal modeling
        if rnn_type.lower() == 'lstm':
            self.rnn = nn.LSTM(hidden_dim, temporal_dim, 
                              batch_first=True, dropout=dropout)
        elif rnn_type.lower() == 'gru':
            self.rnn = nn.GRU(hidden_dim, temporal_dim, 
                             batch_first=True, dropout=dropout)
        else:
            raise ValueError(f"Unknown RNN type: {rnn_type}")
        
        # 3D pose decoder
        self.pose_decoder = nn.Sequential(
            LinearBlock(temporal_dim, hidden_dim, use_bn, activation, dropout),
            *[ResidualBlock(hidden_dim, use_bn, activation, dropout) 
              for _ in range(num_blocks - 2)],
            nn.Linear(hidden_dim, self.output_dim)
        )
        
        print(f"Temporal Martinez Model initialized:")
        print(f"  Sequence length: {sequence_length}")
        print(f"  RNN type: {rnn_type.upper()}")
        print(f"  Temporal dim: {temporal_dim}")
        print(f"  Total parameters: {self.count_parameters():,}")
    
    def count_parameters(self):
        """Count total number of trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
    
    def forward(self, x):
        """
        Forward pass.
        
        Args:
            x: Input 2D pose sequences [batch_size, sequence_length, num_joints_2d * 2]
        
        Returns:
            3D poses [batch_size, num_joints_3d * 3] (only last frame)
        """
        batch_size, seq_len, _ = x.shape
        
        # Encode each frame independently
        x_flat = x.view(-1, self.input_dim)  # [batch_size * seq_len, input_dim]
        encoded = self.pose_encoder(x_flat)  # [batch_size * seq_len, hidden_dim]
        encoded = encoded.view(batch_size, seq_len, -1)  # [batch_size, seq_len, hidden_dim]
        
        # Temporal modeling
        rnn_out, _ = self.rnn(encoded)  # [batch_size, seq_len, temporal_dim]
        
        # Use only the last timestep for prediction
        last_hidden = rnn_out[:, -1, :]  # [batch_size, temporal_dim]
        
        # Decode to 3D pose
        output = self.pose_decoder(last_hidden)  # [batch_size, output_dim]
        
        return output

class EnsembleModel(nn.Module):
    """
    Ensemble of multiple Martinez models for improved performance.
    """
    
    def __init__(self, models: List[nn.Module], weights: Optional[List[float]] = None):
        """
        Initialize ensemble model.
        
        Args:
            models: List of trained models
            weights: Optional weights for averaging (default: equal weights)
        """
        super(EnsembleModel, self).__init__()
        
        self.models = nn.ModuleList(models)
        
        if weights is None:
            self.weights = [1.0 / len(models)] * len(models)
        else:
            assert len(weights) == len(models), "Number of weights must match number of models"
            # Normalize weights
            total_weight = sum(weights)
            self.weights = [w / total_weight for w in weights]
        
        print(f"Ensemble model with {len(models)} models initialized")
        print(f"Model weights: {self.weights}")
    
    def forward(self, x):
        """
        Forward pass through ensemble.
        
        Args:
            x: Input tensor
        
        Returns:
            Weighted average of model predictions
        """
        outputs = []
        
        for model in self.models:
            with torch.no_grad():
                output = model(x)
            outputs.append(output)
        
        # Weighted average
        weighted_output = torch.zeros_like(outputs[0])
        for i, output in enumerate(outputs):
            weighted_output += self.weights[i] * output
        
        return weighted_output

def create_model(model_type: str = 'martinez', **kwargs) -> nn.Module:
    """
    Factory function to create pose estimation models.
    
    Args:
        model_type: Type of model ('martinez', 'temporal', 'ensemble')
        **kwargs: Model-specific arguments
    
    Returns:
        Initialized model
    """
    
    if model_type.lower() == 'martinez':
        return MartinezModel(**kwargs)
    elif model_type.lower() == 'temporal':
        return TemporalMartinezModel(**kwargs)
    elif model_type.lower() == 'ensemble':
        return EnsembleModel(**kwargs)
    else:
        raise ValueError(f"Unknown model type: {model_type}")

def model_summary(model: nn.Module, input_size: tuple):
    """
    Print model summary similar to Keras.
    
    Args:
        model: PyTorch model
        input_size: Input tensor size (without batch dimension)
    """
    def register_hook(module):
        def hook(module, input, output):
            class_name = str(module.__class__).split(".")[-1].split("'")[0]
            module_idx = len(summary)
            
            m_key = f"{class_name}-{module_idx+1}"
            summary[m_key] = {}
            summary[m_key]["input_shape"] = list(input[0].shape)
            summary[m_key]["input_shape"][0] = -1
            
            if isinstance(output, (list, tuple)):
                summary[m_key]["output_shape"] = [[-1] + list(o.shape)[1:] for o in output]
            else:
                summary[m_key]["output_shape"] = list(output.shape)
                summary[m_key]["output_shape"][0] = -1
                
            params = 0
            if hasattr(module, "weight") and hasattr(module.weight, "size"):
                params += torch.prod(torch.LongTensor(list(module.weight.size())))
                summary[m_key]["trainable"] = module.weight.requires_grad
            if hasattr(module, "bias") and hasattr(module.bias, "size"):
                params += torch.prod(torch.LongTensor(list(module.bias.size())))
            summary[m_key]["nb_params"] = params
        
        if not isinstance(module, nn.Sequential) and not isinstance(module, nn.ModuleList):
            hooks.append(module.register_forward_hook(hook))
    
    # Create summary dict
    summary = {}
    hooks = []
    
    model.apply(register_hook)
    
    # Create dummy input
    x = torch.randn(1, *input_size)
    model(x)
    
    # Remove hooks
    for h in hooks:
        h.remove()
    
    # Print summary
    print("=" * 70)
    print(f"{'Layer (type)':<25} {'Output Shape':<20} {'Param #':<15}")
    print("=" * 70)
    
    total_params = 0
    total_output = 0
    trainable_params = 0
    
    for layer in summary:
        line_new = f"{layer:<25} {str(summary[layer]['output_shape']):<20} {summary[layer]['nb_params']:,}"
        total_params += summary[layer]["nb_params"]
        
        if "trainable" in summary[layer]:
            if summary[layer]["trainable"]:
                trainable_params += summary[layer]["nb_params"]
        print(line_new)
    
    print("=" * 70)
    print(f"Total params: {total_params:,}")
    print(f"Trainable params: {trainable_params:,}")
    print(f"Non-trainable params: {total_params - trainable_params:,}")
    print("=" * 70)

if __name__ == "__main__":
    # Test model creation and summary
    print("Testing Martinez Model...")
    
    # Create standard Martinez model
    model = create_model('martinez', num_joints_2d=17, num_joints_3d=17, 
                        hidden_dim=1024, num_blocks=4)
    
    # Print model summary
    model_summary(model, (17 * 2,))
    
    # Test forward pass
    batch_size = 8
    x = torch.randn(batch_size, 17 * 2)
    
    with torch.no_grad():
        output = model(x)
    
    print(f"\nForward pass test:")
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {output.shape}")
    
    # Test temporal model
    print("\n" + "="*50)
    print("Testing Temporal Martinez Model...")
    
    temporal_model = create_model('temporal', num_joints_2d=17, num_joints_3d=17,
                                 sequence_length=16, temporal_dim=256)
    
    # Test temporal forward pass
    x_temporal = torch.randn(batch_size, 16, 17 * 2)
    
    with torch.no_grad():
        output_temporal = temporal_model(x_temporal)
    
    print(f"\nTemporal forward pass test:")
    print(f"Input shape: {x_temporal.shape}")
    print(f"Output shape: {output_temporal.shape}")
    
    print("\nModel tests completed successfully!")