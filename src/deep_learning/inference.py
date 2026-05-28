"""
Inference module for anomaly detection.
"""

import torch
import torch.nn as nn
import numpy as np
from pathlib import Path
from typing import Tuple, Optional, Dict
from tqdm import tqdm

from ..config import InferenceConfig
from ..metrics import (
    calculate_threshold_percentile,
    smooth_predictions,
    filter_short_anomalies
)


class AnomalyDetector:
    """
    Anomaly detector using trained models.
    """
    
    def __init__(
        self,
        model: nn.Module,
        config: InferenceConfig,
        device: torch.device,
        model_type: str = "autoencoder"
    ):
        """
        Initialize anomaly detector.
        
        Args:
            model: Trained PyTorch model
            config: Inference configuration
            device: Device to run inference on
            model_type: Type of model ("autoencoder" or "vae")
        """
        self.model = model
        self.config = config
        self.device = device
        self.model_type = model_type
        self.threshold = None
        
        self.model.eval()
        print(f"AnomalyDetector initialized with error_mode: {self.config.error_mode}")
        if self.config.error_mode in ['tail_only', 'weighted_tail']:
            print(f"Tail error timesteps: {self.config.tail_error_timesteps}")
        if self.config.error_mode == 'weighted_tail':
            print(f"Tail weight scale: {self.config.tail_weight_scale}")
    
    def _compute_batch_error(
        self,
        x: torch.Tensor,
        reconstruction: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute reconstruction error for a batch using the configured error mode.
        
        Supported modes:
            - "full_window": MSE over all timesteps (default, backward compatible)
            - "tail_only": MSE only on the last K timesteps
            - "weighted_tail": Weighted MSE, later timesteps have higher weight
        
        Args:
            x: Input tensor (batch_size, seq_len, input_dim)
            reconstruction: Reconstructed tensor (batch_size, seq_len, input_dim)
            
        Returns:
            Per-sample error tensor (batch_size,)
        """
        mode = self.config.error_mode
        seq_len = x.size(1)
        
        if mode == "full_window":
            return torch.mean((x - reconstruction) ** 2, dim=[1, 2])
        
        elif mode == "tail_only":
            tail_k = min(self.config.tail_error_timesteps, seq_len)
            return torch.mean(
                (x[:, -tail_k:, :] - reconstruction[:, -tail_k:, :]) ** 2,
                dim=[1, 2]
            )
        
        elif mode == "weighted_tail":
            # Linear weights from 1.0 at start to tail_weight_scale at end
            weight_scale = self.config.tail_weight_scale
            weights = torch.linspace(1.0, weight_scale, steps=seq_len, device=x.device)
            weights = weights.unsqueeze(0).unsqueeze(-1)  # (1, seq_len, 1)
            weighted_mse = weights * (x - reconstruction) ** 2
            return weighted_mse.mean(dim=[1, 2])
        
        else:
            raise ValueError(f"Unknown error_mode: {mode}")
    
    def compute_reconstruction_errors(
        self,
        data_loader: torch.utils.data.DataLoader,
        return_latent: bool = False
    ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """
        Compute reconstruction errors for all samples.
        
        Args:
            data_loader: Data loader
            return_latent: Whether to return latent representations
            
        Returns:
            Tuple of (reconstruction_errors, latent_representations)
        """
        errors = []
        latents = [] if return_latent else None
        
        with torch.no_grad():
            for batch in tqdm(data_loader, desc="Computing reconstruction errors"):
                # Get data
                if isinstance(batch, (list, tuple)):
                    x = batch[0].to(self.device)
                else:
                    x = batch.to(self.device)
                
                # Forward pass
                if self.model_type == "autoencoder":
                    reconstruction, latent = self.model(x)
                else:  # VAE
                    reconstruction, mu, logvar = self.model(x)
                    latent = mu  # Use mean as latent representation
                
                # Compute reconstruction error using configured mode
                error = self._compute_batch_error(x, reconstruction)
                errors.append(error.cpu().numpy())
                
                if return_latent:
                    latents.append(latent.cpu().numpy())
        
        errors = np.concatenate(errors)
        
        if return_latent:
            latents = np.concatenate(latents)
            return errors, latents
        
        return errors, None
    
    def fit_threshold(
        self,
        train_errors: np.ndarray,
        strategy: Optional[str] = None,
        percentile: Optional[float] = None
    ) -> float:
        """
        Fit anomaly threshold on training data.
        
        Args:
            train_errors: Reconstruction errors from training data
            strategy: Threshold strategy ("percentile" or "fixed")
            percentile: Percentile value for percentile strategy
            
        Returns:
            Threshold value
        """
        if strategy is None:
            strategy = self.config.threshold_strategy
        
        if strategy == "percentile":
            if percentile is None:
                percentile = self.config.threshold_percentile
            self.threshold = calculate_threshold_percentile(train_errors, percentile)
        elif strategy == "fixed":
            if self.config.fixed_threshold is None:
                raise ValueError("Fixed threshold not specified in config")
            self.threshold = self.config.fixed_threshold
        else:
            raise ValueError(f"Unknown threshold strategy: {strategy}")
        
        print(f"Threshold set to: {self.threshold:.6f} (strategy: {strategy})")
        return self.threshold
    
    def predict(
        self,
        errors: np.ndarray,
        threshold: Optional[float] = None,
        apply_smoothing: bool = True,
        apply_filtering: bool = True
    ) -> np.ndarray:
        """
        Predict anomalies based on reconstruction errors.
        
        Args:
            errors: Reconstruction errors
            threshold: Anomaly threshold (if None, use fitted threshold)
            apply_smoothing: Whether to apply smoothing
            apply_filtering: Whether to filter short anomalies
            
        Returns:
            Binary predictions (0: normal, 1: anomaly)
        """
        if threshold is None:
            if self.threshold is None:
                raise ValueError("Threshold not set. Call fit_threshold first.")
            threshold = self.threshold
        
        # Binary predictions
        predictions = (errors > threshold).astype(int)
        
        # Apply smoothing
        if apply_smoothing:
            predictions = smooth_predictions(
                predictions,
                window_size=self.config.smoothing_window
            )
        
        # Filter short anomalies
        if apply_filtering:
            predictions = filter_short_anomalies(
                predictions,
                min_duration=self.config.min_anomaly_duration
            )
        
        return predictions
    
    def predict_with_scores(
        self,
        data_loader: torch.utils.data.DataLoader,
        threshold: Optional[float] = None,
        return_latent: bool = False
    ) -> Dict[str, np.ndarray]:
        """
        Predict anomalies and return scores and predictions.
        
        Args:
            data_loader: Data loader
            threshold: Anomaly threshold
            return_latent: Whether to return latent representations
            
        Returns:
            Dictionary with 'scores', 'predictions', and optionally 'latent'
        """
        # Compute reconstruction errors
        errors, latents = self.compute_reconstruction_errors(
            data_loader,
            return_latent=return_latent
        )
        
        # Predict anomalies
        predictions = self.predict(errors, threshold)
        
        result = {
            'scores': errors,
            'predictions': predictions
        }
        
        if return_latent:
            result['latent'] = latents
        
        return result
    
    def get_latent_representations(
        self,
        data_loader: torch.utils.data.DataLoader
    ) -> np.ndarray:
        """
        Extract latent representations for all samples.
        
        Args:
            data_loader: Data loader
            
        Returns:
            Latent representations
        """
        latents = []
        
        with torch.no_grad():
            for batch in tqdm(data_loader, desc="Extracting latent representations"):
                # Get data
                if isinstance(batch, (list, tuple)):
                    x = batch[0].to(self.device)
                else:
                    x = batch.to(self.device)
                
                # Encode
                if self.model_type == "autoencoder":
                    latent = self.model.encode(x)
                else:  # VAE
                    mu, logvar = self.model.encode(x)
                    latent = mu  # Use mean as latent representation
                
                latents.append(latent.cpu().numpy())
        
        return np.concatenate(latents)


def load_model_for_inference(
    model_class,
    checkpoint_path: Path,
    config,
    seq_len: int,
    device: torch.device
) -> nn.Module:
    """
    Load trained model for inference.
    
    Args:
        model_class: Model class (LSTMAutoEncoder or LSTMVAE)
        checkpoint_path: Path to checkpoint file
        config: Model configuration
        seq_len: Sequence length
        device: Device to load model on
        
    Returns:
        Loaded model
    """
    # Create model
    model = model_class(config, seq_len)
    
    # Load checkpoint
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    
    # Move to device
    model = model.to(device)
    model.eval()
    
    print(f"Loaded model from {checkpoint_path}")
    print(f"Epoch: {checkpoint['epoch']}, Loss: {checkpoint['loss']:.4f}")
    
    return model
