"""
LSTM Autoencoder for anomaly detection in time series.
"""

import torch
import torch.nn as nn
from typing import Tuple, Optional

from ..config import LSTMAutoEncoderConfig


class LSTMEncoder(nn.Module):
    """
    LSTM Encoder module.
    """
    
    def __init__(
        self,
        input_dim: int,
        hidden_size: int,
        num_layers: int,
        latent_dim: int,
        dropout: float = 0.2,
        bidirectional: bool = False
    ):
        """
        Initialize LSTM Encoder.
        
        Args:
            input_dim: Input feature dimension
            hidden_size: LSTM hidden size
            num_layers: Number of LSTM layers
            latent_dim: Latent space dimension
            dropout: Dropout rate
            bidirectional: Whether to use bidirectional LSTM
        """
        super(LSTMEncoder, self).__init__()
        
        self.input_dim = input_dim
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.latent_dim = latent_dim
        self.bidirectional = bidirectional
        
        # LSTM layer
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
            bidirectional=bidirectional
        )
        
        # Projection to latent space
        lstm_output_size = hidden_size * 2 if bidirectional else hidden_size
        self.fc_latent = nn.Linear(lstm_output_size, latent_dim)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            x: Input tensor (batch_size, seq_len, input_dim)
            
        Returns:
            Latent representation (batch_size, latent_dim)
        """
        # LSTM forward pass
        # output: (batch_size, seq_len, hidden_size * num_directions)
        # hidden: (num_layers * num_directions, batch_size, hidden_size)
        output, (hidden, cell) = self.lstm(x)
        
        # Use the last hidden state
        if self.bidirectional:
            # Concatenate forward and backward hidden states
            hidden = torch.cat([hidden[-2], hidden[-1]], dim=1)
        else:
            hidden = hidden[-1]
        
        # Project to latent space
        latent = self.fc_latent(hidden)
        
        return latent


class LSTMDecoder(nn.Module):
    """
    LSTM Decoder module.
    """
    
    def __init__(
        self,
        latent_dim: int,
        hidden_size: int,
        num_layers: int,
        output_dim: int,
        seq_len: int,
        dropout: float = 0.2
    ):
        """
        Initialize LSTM Decoder.
        
        Args:
            latent_dim: Latent space dimension
            hidden_size: LSTM hidden size
            num_layers: Number of LSTM layers
            output_dim: Output feature dimension
            seq_len: Sequence length to reconstruct
            dropout: Dropout rate
        """
        super(LSTMDecoder, self).__init__()
        
        self.latent_dim = latent_dim
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.output_dim = output_dim
        self.seq_len = seq_len
        
        # Project latent to initial hidden state
        self.fc_hidden = nn.Linear(latent_dim, hidden_size)
        
        # LSTM layer
        self.lstm = nn.LSTM(
            input_size=latent_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0
        )
        
        # Output projection
        self.fc_output = nn.Linear(hidden_size, output_dim)
        
    def forward(self, latent: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            latent: Latent representation (batch_size, latent_dim)
            
        Returns:
            Reconstructed sequence (batch_size, seq_len, output_dim)
        """
        batch_size = latent.size(0)
        
        # Repeat latent vector for each time step
        # (batch_size, seq_len, latent_dim)
        decoder_input = latent.unsqueeze(1).repeat(1, self.seq_len, 1)
        
        # Initialize hidden state
        hidden = self.fc_hidden(latent)
        hidden = hidden.unsqueeze(0).repeat(self.num_layers, 1, 1)
        cell = torch.zeros_like(hidden)
        
        # LSTM forward pass
        output, _ = self.lstm(decoder_input, (hidden, cell))
        
        # Project to output dimension
        reconstruction = self.fc_output(output)
        
        return reconstruction


class LSTMAutoEncoder(nn.Module):
    """
    LSTM Autoencoder for time series anomaly detection.
    """
    
    def __init__(self, config: LSTMAutoEncoderConfig, seq_len: int):
        """
        Initialize LSTM Autoencoder.
        
        Args:
            config: Model configuration
            seq_len: Sequence length
        """
        super(LSTMAutoEncoder, self).__init__()
        
        self.config = config
        self.seq_len = seq_len
        
        # Encoder
        self.encoder = LSTMEncoder(
            input_dim=config.input_dim,
            hidden_size=config.hidden_size,
            num_layers=config.num_layers,
            latent_dim=config.latent_dim,
            dropout=config.dropout,
            bidirectional=config.bidirectional
        )
        
        # Decoder
        self.decoder = LSTMDecoder(
            latent_dim=config.latent_dim,
            hidden_size=config.hidden_size,
            num_layers=config.num_layers,
            output_dim=config.input_dim,
            seq_len=seq_len,
            dropout=config.dropout
        )
        
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass.
        
        Args:
            x: Input tensor (batch_size, seq_len, input_dim)
            
        Returns:
            Tuple of (reconstruction, latent)
        """
        # Encode
        latent = self.encoder(x)
        
        # Decode
        reconstruction = self.decoder(latent)
        
        return reconstruction, latent
    
    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """
        Encode input to latent space.
        
        Args:
            x: Input tensor (batch_size, seq_len, input_dim)
            
        Returns:
            Latent representation (batch_size, latent_dim)
        """
        return self.encoder(x)
    
    def decode(self, latent: torch.Tensor) -> torch.Tensor:
        """
        Decode latent representation.
        
        Args:
            latent: Latent representation (batch_size, latent_dim)
            
        Returns:
            Reconstructed sequence (batch_size, seq_len, output_dim)
        """
        return self.decoder(latent)
    
    def get_reconstruction_error(
        self,
        x: torch.Tensor,
        reduction: str = 'none',
        error_mode: str = 'full_window',
        tail_k: Optional[int] = None,
        tail_weight_scale: float = 3.0
    ) -> torch.Tensor:
        """
        Compute reconstruction error.
        
        Args:
            x: Input tensor (batch_size, seq_len, input_dim)
            reduction: Reduction method ('none', 'mean', 'sum')
            error_mode: 'full_window', 'tail_only', or 'weighted_tail'
            tail_k: Number of last timesteps for tail modes (default: seq_len//6)
            tail_weight_scale: Max weight for weighted_tail mode
            
        Returns:
            Reconstruction error
        """
        reconstruction, _ = self.forward(x)
        seq_len = x.size(1)
        
        if error_mode == 'full_window':
            error = (x - reconstruction) ** 2
        elif error_mode == 'tail_only':
            k = tail_k if tail_k is not None else max(1, seq_len // 6)
            k = min(k, seq_len)
            error = (x[:, -k:, :] - reconstruction[:, -k:, :]) ** 2
        elif error_mode == 'weighted_tail':
            weights = torch.linspace(1.0, tail_weight_scale, steps=seq_len, device=x.device)
            weights = weights.unsqueeze(0).unsqueeze(-1)
            error = weights * (x - reconstruction) ** 2
        else:
            raise ValueError(f"Unknown error_mode: {error_mode}")
        
        if reduction == 'none':
            return error.mean(dim=[1, 2])
        elif reduction == 'mean':
            return error.mean()
        elif reduction == 'sum':
            return error.sum()
        else:
            raise ValueError(f"Unknown reduction: {reduction}")


def create_lstm_autoencoder(
    config: LSTMAutoEncoderConfig,
    seq_len: int,
    device: Optional[torch.device] = None
) -> LSTMAutoEncoder:
    """
    Create and initialize LSTM Autoencoder.
    
    Args:
        config: Model configuration
        seq_len: Sequence length
        device: Device to place model on
        
    Returns:
        Initialized model
    """
    model = LSTMAutoEncoder(config, seq_len)
    
    # Initialize weights
    for name, param in model.named_parameters():
        if 'weight' in name:
            if 'lstm' in name:
                nn.init.xavier_uniform_(param)
            else:
                nn.init.kaiming_normal_(param)
        elif 'bias' in name:
            nn.init.constant_(param, 0)
    
    if device is not None:
        model = model.to(device)
    
    return model
