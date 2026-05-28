"""
PyTorch dataset classes for CMAPSS data.
"""

import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np
from typing import Tuple, Optional


class CMAPSSWindowDataset(Dataset):
    """
    PyTorch Dataset for windowed CMAPSS data.
    """
    
    def __init__(
        self,
        windows: np.ndarray,
        labels: Optional[np.ndarray] = None,
        unit_ids: Optional[np.ndarray] = None
    ):
        """
        Initialize dataset.
        
        Args:
            windows: Array of shape (num_samples, window_size, num_features)
            labels: Array of shape (num_samples,) with anomaly labels
            unit_ids: Array of shape (num_samples,) with unit identifiers
        """
        self.windows = torch.FloatTensor(windows)
        self.labels = torch.LongTensor(labels) if labels is not None else None
        self.unit_ids = torch.LongTensor(unit_ids) if unit_ids is not None else None
        
    def __len__(self) -> int:
        """Return dataset size."""
        return len(self.windows)
    
    def __getitem__(self, idx: int) -> Tuple:
        """
        Get item by index.
        
        Args:
            idx: Index
            
        Returns:
            Tuple of (window, label, unit_id) or just window if labels not provided
        """
        window = self.windows[idx]
        
        if self.labels is not None:
            label = self.labels[idx]
            if self.unit_ids is not None:
                return window, label, self.unit_ids[idx]
            return window, label
        
        return window


class CMAPSSNormalDataset(Dataset):
    """
    PyTorch Dataset that returns only normal samples (for unsupervised training).
    """
    
    def __init__(
        self,
        windows: np.ndarray,
        labels: np.ndarray,
        unit_ids: Optional[np.ndarray] = None
    ):
        """
        Initialize dataset with only normal samples.
        
        Args:
            windows: Array of shape (num_samples, window_size, num_features)
            labels: Array of shape (num_samples,) with anomaly labels
            unit_ids: Array of shape (num_samples,) with unit identifiers
        """
        # Filter only normal samples (label == 0)
        normal_mask = labels == 0
        
        self.windows = torch.FloatTensor(windows[normal_mask])
        self.labels = torch.LongTensor(labels[normal_mask])
        self.unit_ids = torch.LongTensor(unit_ids[normal_mask]) if unit_ids is not None else None
        
        print(f"Normal dataset created: {len(self.windows)} samples (filtered from {len(windows)} total)")
        
    def __len__(self) -> int:
        """Return dataset size."""
        return len(self.windows)
    
    def __getitem__(self, idx: int) -> torch.Tensor:
        """
        Get item by index.
        
        Args:
            idx: Index
            
        Returns:
            Window tensor
        """
        return self.windows[idx]


def create_dataloaders(
    train_windows: np.ndarray,
    train_labels: np.ndarray,
    train_unit_ids: np.ndarray,
    val_windows: Optional[np.ndarray] = None,
    val_labels: Optional[np.ndarray] = None,
    val_unit_ids: Optional[np.ndarray] = None,
    batch_size: int = 64,
    normal_only: bool = True,
    num_workers: int = 0,
    shuffle: bool = True
) -> Tuple[DataLoader, Optional[DataLoader]]:
    """
    Create PyTorch DataLoaders for training and validation.
    
    Args:
        train_windows: Training windows
        train_labels: Training labels
        train_unit_ids: Training unit IDs
        val_windows: Validation windows
        val_labels: Validation labels
        val_unit_ids: Validation unit IDs
        batch_size: Batch size
        normal_only: Whether to use only normal samples for training
        num_workers: Number of worker processes
        shuffle: Whether to shuffle training data
        
    Returns:
        Tuple of (train_loader, val_loader)
    """
    # Create training dataset
    if normal_only:
        train_dataset = CMAPSSNormalDataset(train_windows, train_labels, train_unit_ids)
    else:
        train_dataset = CMAPSSWindowDataset(train_windows, train_labels, train_unit_ids)
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=True
    )
    
    # Create validation dataset if provided
    val_loader = None
    if val_windows is not None:
        if normal_only:
            val_dataset = CMAPSSNormalDataset(val_windows, val_labels, val_unit_ids)
        else:
            val_dataset = CMAPSSWindowDataset(val_windows, val_labels, val_unit_ids)
        
        val_loader = DataLoader(
            val_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=True
        )
    
    return train_loader, val_loader


def split_train_val(
    windows: np.ndarray,
    labels: np.ndarray,
    unit_ids: np.ndarray,
    val_split: float = 0.2,
    random_seed: int = 42
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Split data into train and validation sets by unit_id.
    
    Args:
        windows: Windows array
        labels: Labels array
        unit_ids: Unit IDs array
        val_split: Validation split ratio
        random_seed: Random seed
        
    Returns:
        Tuple of (train_windows, train_labels, train_unit_ids, 
                  val_windows, val_labels, val_unit_ids)
    """
    np.random.seed(random_seed)
    
    # Get unique unit IDs
    unique_units = np.unique(unit_ids)
    np.random.shuffle(unique_units)
    
    # Split units
    n_val_units = int(len(unique_units) * val_split)
    val_units = unique_units[:n_val_units]
    train_units = unique_units[n_val_units:]
    
    # Create masks
    train_mask = np.isin(unit_ids, train_units)
    val_mask = np.isin(unit_ids, val_units)
    
    # Split data
    train_windows = windows[train_mask]
    train_labels = labels[train_mask]
    train_unit_ids = unit_ids[train_mask]
    
    val_windows = windows[val_mask]
    val_labels = labels[val_mask]
    val_unit_ids = unit_ids[val_mask]
    
    print(f"Train: {len(train_windows)} samples from {len(train_units)} units")
    print(f"Val: {len(val_windows)} samples from {len(val_units)} units")
    
    return train_windows, train_labels, train_unit_ids, val_windows, val_labels, val_unit_ids
