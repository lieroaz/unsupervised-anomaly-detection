"""
Isolation Forest model for anomaly detection.
"""

import numpy as np
from sklearn.ensemble import IsolationForest
from typing import Dict, Optional
import pickle
from pathlib import Path

from ..config import ClassicalModelConfig


class IsolationForestDetector:
    """
    Isolation Forest anomaly detector.
    """
    
    def __init__(self, config: ClassicalModelConfig):
        """
        Initialize Isolation Forest detector.
        
        Args:
            config: Classical model configuration
        """
        self.config = config
        self.model = IsolationForest(**config.isolation_forest_params)
        self.is_fitted = False
        
    def fit(self, X: np.ndarray) -> None:
        """
        Fit the model on normal data.
        
        Args:
            X: Training data (n_samples, n_features)
        """
        print(f"Training Isolation Forest on {X.shape[0]} samples...")
        self.model.fit(X)
        self.is_fitted = True
        print("Isolation Forest training completed.")
        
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
        
        # Isolation Forest returns -1 for anomalies, 1 for normal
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
        
        # Get decision function scores (negative = anomalous)
        scores = self.model.decision_function(X)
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
        print(f"Isolation Forest model saved to {filepath}")
    
    def load(self, filepath: Path) -> None:
        """
        Load model from file.
        
        Args:
            filepath: Path to model file
        """
        with open(filepath, 'rb') as f:
            self.model = pickle.load(f)
        self.is_fitted = True
        print(f"Isolation Forest model loaded from {filepath}")
