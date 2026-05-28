"""
LSTM Variational Autoencoder for anomaly detection in time series.
"""

import torch
import torch.nn as nn
from typing import Tuple, Optional

from ..config import LSTMVAEConfig


class LSTMVAEEncoder(nn.Module):
    """
    LSTM VAE Encoder module.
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
        Initialize LSTM VAE Encoder.
        
        Args:
            input_dim: Input feature dimension
            hidden_size: LSTM hidden size
            num_layers: Number of LSTM layers
            latent_dim: Latent space dimension
            dropout: Dropout rate
            bidirectional: Whether to use bidirectional LSTM
        """
        super(LSTMVAEEncoder, self).__init__()
        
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
        
        # Projection to latent space parameters
        lstm_output_size = hidden_size * 2 if bidirectional else hidden_size
        self.fc_mu = nn.Linear(lstm_output_size, latent_dim)
        self.fc_logvar = nn.Linear(lstm_output_size, latent_dim)
        
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass.
        
        Args:
            x: Input tensor (batch_size, seq_len, input_dim)
            
        Returns:
            Tuple of (mu, logvar)
        """
        # LSTM forward pass
        output, (hidden, cell) = self.lstm(x)
        
        # Use the last hidden state
        if self.bidirectional:
            # Concatenate forward and backward hidden states
            hidden = torch.cat([hidden[-2], hidden[-1]], dim=1)
        else:
            hidden = hidden[-1]
        
        # Compute mu and logvar
        mu = self.fc_mu(hidden)
        logvar = self.fc_logvar(hidden)
        
        return mu, logvar


class LSTMVAEDecoder(nn.Module):
    """
    LSTM VAE Decoder module.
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
        Initialize LSTM VAE Decoder.
        
        Args:
            latent_dim: Latent space dimension
            hidden_size: LSTM hidden size
            num_layers: Number of LSTM layers
            output_dim: Output feature dimension
            seq_len: Sequence length to reconstruct
            dropout: Dropout rate
        """
        super(LSTMVAEDecoder, self).__init__()
        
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
        
    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            z: Latent sample (batch_size, latent_dim)
            
        Returns:
            Reconstructed sequence (batch_size, seq_len, output_dim)
        """
        batch_size = z.size(0)
        
        # Repeat latent vector for each time step
        decoder_input = z.unsqueeze(1).repeat(1, self.seq_len, 1)
        
        # Initialize hidden state
        hidden = self.fc_hidden(z)
        hidden = hidden.unsqueeze(0).repeat(self.num_layers, 1, 1)
        cell = torch.zeros_like(hidden)
        
        # LSTM forward pass
        output, _ = self.lstm(decoder_input, (hidden, cell))
        
        # Project to output dimension
        reconstruction = self.fc_output(output)
        
        return reconstruction


class LSTMVAE(nn.Module):
    """
    LSTM Variational Autoencoder for time series anomaly detection.
    """
    
    def __init__(self, config: LSTMVAEConfig, seq_len: int):
        """
        Initialize LSTM VAE.
        
        Args:
            config: Model configuration
            seq_len: Sequence length
        """
        super(LSTMVAE, self).__init__()
        
        self.config = config
        self.seq_len = seq_len
        
        # Encoder
        self.encoder = LSTMVAEEncoder(
            input_dim=config.input_dim,
            hidden_size=config.hidden_size,
            num_layers=config.num_layers,
            latent_dim=config.latent_dim,
            dropout=config.dropout,
            bidirectional=config.bidirectional
        )
        
        # Decoder
        self.decoder = LSTMVAEDecoder(
            latent_dim=config.latent_dim,
            hidden_size=config.hidden_size,
            num_layers=config.num_layers,
            output_dim=config.input_dim,
            seq_len=seq_len,
            dropout=config.dropout
        )
        
    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        """
        Reparameterization trick.
        
        Args:
            mu: Mean of latent distribution
            logvar: Log variance of latent distribution
            
        Returns:
            Sampled latent vector
        """
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std
    
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Forward pass.
        
        Args:
            x: Input tensor (batch_size, seq_len, input_dim)
            
        Returns:
            Tuple of (reconstruction, mu, logvar)
        """
        # Encode
        mu, logvar = self.encoder(x)
        
        # Reparameterize
        z = self.reparameterize(mu, logvar)
        
        # Decode
        reconstruction = self.decoder(z)
        
        return reconstruction, mu, logvar
    
    def encode(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Encode input to latent distribution parameters.
        
        Args:
            x: Input tensor (batch_size, seq_len, input_dim)
            
        Returns:
            Tuple of (mu, logvar)
        """
        return self.encoder(x)
    
    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """
        Decode latent representation.
        
        Args:
            z: Latent representation (batch_size, latent_dim)
            
        Returns:
            Reconstructed sequence (batch_size, seq_len, output_dim)
        """
        return self.decoder(z)
    
    def sample(self, num_samples: int, device: torch.device) -> torch.Tensor:
        """
        Sample from the latent space.
        
        Args:
            num_samples: Number of samples to generate
            device: Device to generate samples on
            
        Returns:
            Generated sequences (num_samples, seq_len, output_dim)
        """
        z = torch.randn(num_samples, self.config.latent_dim).to(device)
        samples = self.decode(z)
        return samples
    
    def get_reconstruction_error(
        self,
        x: torch.Tensor,
        reduction: str = 'none'
    ) -> torch.Tensor:
        """
        Compute reconstruction error.
        
        Args:
            x: Input tensor (batch_size, seq_len, input_dim)
            reduction: Reduction method ('none', 'mean', 'sum')
            
        Returns:
            Reconstruction error
        """
        reconstruction, _, _ = self.forward(x)
        
        # Compute MSE
        error = (x - reconstruction) ** 2
        
        if reduction == 'none':
            # Return per-sample error (batch_size,)
            return error.mean(dim=[1, 2])
        elif reduction == 'mean':
            return error.mean()
        elif reduction == 'sum':
            return error.sum()
        else:
            raise ValueError(f"Unknown reduction: {reduction}")


def vae_loss_function(
    x: torch.Tensor,
    reconstruction: torch.Tensor,
    mu: torch.Tensor,
    logvar: torch.Tensor,
    beta: float = 1.0
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    VAE loss function (reconstruction loss + KL divergence).
    
    Args:
        x: Original input
        reconstruction: Reconstructed input
        mu: Mean of latent distribution
        logvar: Log variance of latent distribution
        beta: Weight for KL divergence term
        
    Returns:
        Tuple of (total_loss, reconstruction_loss, kl_loss)
    """
    # Reconstruction loss (MSE)
    recon_loss = torch.mean((x - reconstruction) ** 2)
    
    # KL divergence loss
    # KL(N(mu, sigma) || N(0, 1)) = -0.5 * sum(1 + log(sigma^2) - mu^2 - sigma^2)
    kl_loss = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())
    
    # Total loss
    total_loss = recon_loss + beta * kl_loss
    
    return total_loss, recon_loss, kl_loss


def create_lstm_vae(
    config: LSTMVAEConfig,
    seq_len: int,
    device: Optional[torch.device] = None
) -> LSTMVAE:
    """
    Create and initialize LSTM VAE.
    
    Args:
        config: Model configuration
        seq_len: Sequence length
        device: Device to place model on
        
    Returns:
        Initialized model
    """
    model = LSTMVAE(config, seq_len)
    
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
