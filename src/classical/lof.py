"""
Local Outlier Factor model for anomaly detection.
"""

import numpy as np
from sklearn.neighbors import LocalOutlierFactor
from typing import Dict, Optional
import pickle
from pathlib import Path

from ..config import ClassicalModelConfig


class LOFDetector:
    """
    Local Outlier Factor anomaly detector.
    """
    
    def __init__(self, config: ClassicalModelConfig):
        """
        Initialize LOF detector.
        
        Args:
            config: Classical model configuration
        """
        self.config = config
        self.model = LocalOutlierFactor(**config.lof_params)
        self.is_fitted = False
        
    def fit(self, X: np.ndarray) -> None:
        """
        Fit the model on normal data.
        
        Args:
            X: Training data (n_samples, n_features)
        """
        print(f"Training Local Outlier Factor on {X.shape[0]} samples...")
        self.model.fit(X)
        self.is_fitted = True
        print("Local Outlier Factor training completed.")
        
    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Predict anomalies.
        
        Args:
            X: Input data (n_samples, n_features)
            
        Returns:
            Binary predictions (0: normal, 1: anomaly)
        """
        if not self.is_fitted:
            raise ValueError("Model not fitted. Call fit() first.")
        
        # LOF returns -1 for anomalies, 1 for normal
        predictions = self.model.predict(X)
        # Convert to 0/1 format
        return (predictions == -1).astype(int)
    
    def score_samples(self, X: np.ndarray) -> np.ndarray:
        """
        Compute anomaly scores.
        
        Args:
            X: Input data (n_samples, n_features)
            
        Returns:
            Anomaly scores (higher = more anomalous)
        """
        if not self.is_fitted:
            raise ValueError("Model not fitted. Call fit() first.")
        
        # Get negative outlier factor scores (more negative = more anomalous)
        scores = self.model.score_samples(X)
        # Invert so higher scores = more anomalous
        return -scores
    
    def save(self, filepath: Path) -> None:
        """
        Save model to file.
        
        Args:
            filepath: Path to save model
        """
        filepath.parent.mkdir(parents=True, exist_ok=True)
        with open(filepath, 'wb') as f:
            pickle.dump(self.model, f)
        print(f"LOF model saved to {filepath}")
    
    def load(self, filepath: Path) -> None:
        """
        Load model from file.
        
        Args:
            filepath: Path to model file
        """
        with open(filepath, 'rb') as f:
            self.model = pickle.load(f)
        self.is_fitted = True
        print(f"LOF model loaded from {filepath}")
