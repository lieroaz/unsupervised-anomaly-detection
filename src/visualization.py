"""
Visualization utilities for anomaly detection.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from typing import Optional, List, Tuple, Dict
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

from .config import VisualizationConfig, FIGURES_DIR


# Set style
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")


def plot_sensor_trajectories(
    df: pd.DataFrame,
    sensor_cols: List[str],
    unit_ids: Optional[List[int]] = None,
    n_units: int = 5,
    save_path: Optional[Path] = None,
    figsize: Tuple[int, int] = (15, 10)
) -> None:
    """
    Plot sensor trajectories for multiple units.
    
    Args:
        df: Dataframe with sensor data
        sensor_cols: List of sensor column names
        unit_ids: Specific unit IDs to plot (if None, random selection)
        n_units: Number of units to plot
        save_path: Path to save figure
        figsize: Figure size
    """
    if unit_ids is None:
        unit_ids = np.random.choice(df['unit_id'].unique(), size=min(n_units, len(df['unit_id'].unique())), replace=False)
    
    n_sensors = len(sensor_cols)
    n_cols = 3
    n_rows = (n_sensors + n_cols - 1) // n_cols
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=figsize)
    axes = axes.flatten()
    
    for idx, sensor in enumerate(sensor_cols):
        ax = axes[idx]
        
        for unit_id in unit_ids:
            unit_df = df[df['unit_id'] == unit_id].sort_values('cycle')
            ax.plot(unit_df['cycle'], unit_df[sensor], alpha=0.7, label=f'Unit {unit_id}')
        
        ax.set_xlabel('Cycle')
        ax.set_ylabel(sensor)
        ax.set_title(f'{sensor} Trajectories')
        if idx == 0:
            ax.legend()
        ax.grid(True, alpha=0.3)
    
    # Hide unused subplots
    for idx in range(n_sensors, len(axes)):
        axes[idx].axis('off')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved sensor trajectories to {save_path}")
    
    plt.show()


def plot_correlation_matrix(
    df: pd.DataFrame,
    feature_cols: List[str],
    save_path: Optional[Path] = None,
    figsize: Tuple[int, int] = (12, 10)
) -> None:
    """
    Plot correlation matrix heatmap.
    
    Args:
        df: Dataframe with features
        feature_cols: List of feature column names
        save_path: Path to save figure
        figsize: Figure size
    """
    corr_matrix = df[feature_cols].corr()
    
    plt.figure(figsize=figsize)
    sns.heatmap(corr_matrix, cmap='coolwarm', center=0, 
                square=True, linewidths=0.5, cbar_kws={"shrink": 0.8},
                annot=False)
    plt.title('Feature Correlation Matrix', fontsize=16, fontweight='bold')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved correlation matrix to {save_path}")
    
    plt.show()


def plot_rul_distribution(
    df: pd.DataFrame,
    save_path: Optional[Path] = None,
    figsize: Tuple[int, int] = (12, 5)
) -> None:
    """
    Plot RUL distribution and engine lifetime distribution.
    
    Args:
        df: Dataframe with RUL column
        save_path: Path to save figure
        figsize: Figure size
    """
    fig, axes = plt.subplots(1, 2, figsize=figsize)
    
    # RUL distribution
    axes[0].hist(df['RUL'], bins=50, edgecolor='black', alpha=0.7)
    axes[0].set_xlabel('Remaining Useful Life (cycles)')
    axes[0].set_ylabel('Frequency')
    axes[0].set_title('RUL Distribution')
    axes[0].grid(True, alpha=0.3)
    
    # Engine lifetime distribution
    max_cycles = df.groupby('unit_id')['cycle'].max()
    axes[1].hist(max_cycles, bins=30, edgecolor='black', alpha=0.7, color='orange')
    axes[1].set_xlabel('Engine Lifetime (cycles)')
    axes[1].set_ylabel('Frequency')
    axes[1].set_title('Engine Lifetime Distribution')
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved RUL distribution to {save_path}")
    
    plt.show()


def plot_degradation_patterns(
    df: pd.DataFrame,
    sensor_cols: List[str],
    n_sensors: int = 6,
    save_path: Optional[Path] = None,
    figsize: Tuple[int, int] = (15, 10)
) -> None:
    """
    Plot sensor degradation patterns (normal vs anomaly).
    
    Args:
        df: Dataframe with sensor data and anomaly labels
        sensor_cols: List of sensor column names
        n_sensors: Number of sensors to plot
        save_path: Path to save figure
        figsize: Figure size
    """
    selected_sensors = sensor_cols[:n_sensors]
    
    n_cols = 3
    n_rows = (n_sensors + n_cols - 1) // n_cols
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=figsize)
    axes = axes.flatten()
    
    normal_df = df[df['anomaly'] == 0]
    anomaly_df = df[df['anomaly'] == 1]
    
    for idx, sensor in enumerate(selected_sensors):
        ax = axes[idx]
        
        ax.hist(normal_df[sensor], bins=30, alpha=0.6, label='Normal', color='green', edgecolor='black')
        ax.hist(anomaly_df[sensor], bins=30, alpha=0.6, label='Anomaly', color='red', edgecolor='black')
        
        ax.set_xlabel(sensor)
        ax.set_ylabel('Frequency')
        ax.set_title(f'{sensor} Distribution')
        ax.legend()
        ax.grid(True, alpha=0.3)
    
    # Hide unused subplots
    for idx in range(n_sensors, len(axes)):
        axes[idx].axis('off')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved degradation patterns to {save_path}")
    
    plt.show()


def plot_latent_space_2d(
    features: np.ndarray,
    labels: np.ndarray,
    method: str = 'pca',
    save_path: Optional[Path] = None,
    figsize: Tuple[int, int] = (10, 8),
    config: Optional[VisualizationConfig] = None
) -> None:
    """
    Plot 2D latent space visualization.
    
    Args:
        features: Feature array (n_samples, n_features)
        labels: Binary labels (0: normal, 1: anomaly)
        method: Dimensionality reduction method ('pca', 'tsne', 'umap')
        save_path: Path to save figure
        figsize: Figure size
        config: Visualization configuration
    """
    if config is None:
        config = VisualizationConfig()
    
    # Reduce to 2D
    if method == 'pca':
        reducer = PCA(n_components=2, random_state=42)
        reduced = reducer.fit_transform(features)
        title = f'PCA Latent Space (Variance: {reducer.explained_variance_ratio_.sum():.2%})'
    elif method == 'tsne':
        reducer = TSNE(n_components=2, random_state=42, 
                      perplexity=config.tsne_perplexity, 
                      max_iter=config.tsne_n_iter)
        reduced = reducer.fit_transform(features)
        title = 't-SNE Latent Space'
    elif method == 'umap':
        try:
            from umap import UMAP
            reducer = UMAP(n_components=2, random_state=42,
                          n_neighbors=config.umap_n_neighbors,
                          min_dist=config.umap_min_dist)
            reduced = reducer.fit_transform(features)
            title = 'UMAP Latent Space'
        except ImportError:
            print("UMAP not installed. Using PCA instead.")
            reducer = PCA(n_components=2, random_state=42)
            reduced = reducer.fit_transform(features)
            title = 'PCA Latent Space'
    else:
        raise ValueError(f"Unknown method: {method}")
    
    # Plot
    plt.figure(figsize=figsize)
    
    normal_mask = labels == 0
    anomaly_mask = labels == 1
    
    plt.scatter(reduced[normal_mask, 0], reduced[normal_mask, 1], 
               c=config.color_normal, alpha=0.6, s=20, label='Normal', edgecolors='k', linewidth=0.3)
    plt.scatter(reduced[anomaly_mask, 0], reduced[anomaly_mask, 1], 
               c=config.color_anomaly, alpha=0.8, s=30, label='Anomaly', edgecolors='k', linewidth=0.3)
    
    plt.xlabel('Component 1')
    plt.ylabel('Component 2')
    plt.title(title, fontsize=14, fontweight='bold')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved latent space visualization to {save_path}")
    
    plt.show()


def plot_reconstruction_errors(
    errors: np.ndarray,
    labels: np.ndarray,
    threshold: float,
    save_path: Optional[Path] = None,
    figsize: Tuple[int, int] = (14, 6),
    config: Optional[VisualizationConfig] = None
) -> None:
    """
    Plot reconstruction errors with threshold.
    
    Args:
        errors: Reconstruction errors
        labels: True binary labels
        threshold: Anomaly threshold
        save_path: Path to save figure
        figsize: Figure size
        config: Visualization configuration
    """
    if config is None:
        config = VisualizationConfig()
    
    fig, axes = plt.subplots(1, 2, figsize=figsize)
    
    # Time series plot
    ax = axes[0]
    normal_mask = labels == 0
    anomaly_mask = labels == 1
    
    ax.scatter(np.where(normal_mask)[0], errors[normal_mask], 
              c=config.color_normal, alpha=0.5, s=10, label='Normal')
    ax.scatter(np.where(anomaly_mask)[0], errors[anomaly_mask], 
              c=config.color_anomaly, alpha=0.7, s=10, label='Anomaly')
    ax.axhline(y=threshold, color=config.color_threshold, linestyle='--', 
              linewidth=2, label=f'Threshold ({threshold:.4f})')
    
    ax.set_xlabel('Sample Index')
    ax.set_ylabel('Reconstruction Error')
    ax.set_title('Reconstruction Errors Over Time')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Distribution plot
    ax = axes[1]
    ax.hist(errors[normal_mask], bins=50, alpha=0.6, label='Normal', 
           color=config.color_normal, edgecolor='black')
    ax.hist(errors[anomaly_mask], bins=50, alpha=0.6, label='Anomaly', 
           color=config.color_anomaly, edgecolor='black')
    ax.axvline(x=threshold, color=config.color_threshold, linestyle='--', 
              linewidth=2, label=f'Threshold')
    
    ax.set_xlabel('Reconstruction Error')
    ax.set_ylabel('Frequency')
    ax.set_title('Reconstruction Error Distribution')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved reconstruction errors to {save_path}")
    
    plt.show()


def plot_roc_curve(
    y_true: np.ndarray,
    y_scores: np.ndarray,
    model_name: str = "Model",
    save_path: Optional[Path] = None,
    figsize: Tuple[int, int] = (8, 8)
) -> None:
    """
    Plot ROC curve.
    
    Args:
        y_true: True binary labels
        y_scores: Anomaly scores
        model_name: Model name for legend
        save_path: Path to save figure
        figsize: Figure size
    """
    from sklearn.metrics import roc_curve, roc_auc_score
    
    fpr, tpr, _ = roc_curve(y_true, y_scores)
    auc = roc_auc_score(y_true, y_scores)
    
    plt.figure(figsize=figsize)
    plt.plot(fpr, tpr, linewidth=2, label=f'{model_name} (AUC = {auc:.4f})')
    plt.plot([0, 1], [0, 1], 'k--', linewidth=1, label='Random')
    
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curve', fontsize=14, fontweight='bold')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved ROC curve to {save_path}")
    
    plt.show()


def plot_precision_recall_curve(
    y_true: np.ndarray,
    y_scores: np.ndarray,
    model_name: str = "Model",
    save_path: Optional[Path] = None,
    figsize: Tuple[int, int] = (8, 8)
) -> None:
    """
    Plot Precision-Recall curve.
    
    Args:
        y_true: True binary labels
        y_scores: Anomaly scores
        model_name: Model name for legend
        save_path: Path to save figure
        figsize: Figure size
    """
    from sklearn.metrics import precision_recall_curve, average_precision_score
    
    precision, recall, _ = precision_recall_curve(y_true, y_scores)
    ap = average_precision_score(y_true, y_scores)
    
    plt.figure(figsize=figsize)
    plt.plot(recall, precision, linewidth=2, label=f'{model_name} (AP = {ap:.4f})')
    
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.title('Precision-Recall Curve', fontsize=14, fontweight='bold')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved PR curve to {save_path}")
    
    plt.show()


def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    save_path: Optional[Path] = None,
    figsize: Tuple[int, int] = (8, 6)
) -> None:
    """
    Plot confusion matrix.
    
    Args:
        y_true: True binary labels
        y_pred: Predicted binary labels
        save_path: Path to save figure
        figsize: Figure size
    """
    from sklearn.metrics import confusion_matrix
    
    cm = confusion_matrix(y_true, y_pred)
    
    plt.figure(figsize=figsize)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=['Normal', 'Anomaly'],
                yticklabels=['Normal', 'Anomaly'],
                cbar_kws={'label': 'Count'})
    
    plt.xlabel('Predicted Label')
    plt.ylabel('True Label')
    plt.title('Confusion Matrix', fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved confusion matrix to {save_path}")
    
    plt.show()


def plot_model_comparison(
    results: Dict[str, Dict[str, float]],
    metrics: List[str] = ['precision', 'recall', 'f1', 'roc_auc'],
    save_path: Optional[Path] = None,
    figsize: Tuple[int, int] = (12, 6)
) -> None:
    """
    Plot comparison of multiple models.
    
    Args:
        results: Dictionary mapping model names to metric dictionaries
        metrics: List of metrics to compare
        save_path: Path to save figure
        figsize: Figure size
    """
    models = list(results.keys())
    n_metrics = len(metrics)
    
    fig, axes = plt.subplots(1, n_metrics, figsize=figsize)
    if n_metrics == 1:
        axes = [axes]
    
    for idx, metric in enumerate(metrics):
        ax = axes[idx]
        values = [results[model].get(metric, 0) for model in models]
        
        bars = ax.bar(range(len(models)), values, alpha=0.7, edgecolor='black')
        
        # Color bars
        for bar, value in zip(bars, values):
            if value >= 0.8:
                bar.set_color('green')
            elif value >= 0.6:
                bar.set_color('orange')
            else:
                bar.set_color('red')
        
        ax.set_xticks(range(len(models)))
        ax.set_xticklabels(models, rotation=45, ha='right')
        ax.set_ylabel(metric.upper())
        ax.set_title(f'{metric.upper()} Comparison')
        ax.set_ylim([0, 1.0])
        ax.grid(True, alpha=0.3, axis='y')
        
        # Add value labels on bars
        for i, v in enumerate(values):
            ax.text(i, v + 0.02, f'{v:.3f}', ha='center', va='bottom', fontsize=9)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved model comparison to {save_path}")
    
    plt.show()


def plot_training_history(
    history: Dict[str, List[float]],
    save_path: Optional[Path] = None,
    figsize: Tuple[int, int] = (12, 5)
) -> None:
    """
    Plot training history (loss curves).
    
    Args:
        history: Dictionary with 'train_loss' and optionally 'val_loss'
        save_path: Path to save figure
        figsize: Figure size
    """
    fig, ax = plt.subplots(1, 1, figsize=figsize)
    
    epochs = range(1, len(history['train_loss']) + 1)
    
    ax.plot(epochs, history['train_loss'], 'b-', linewidth=2, label='Training Loss')
    
    if 'val_loss' in history:
        ax.plot(epochs, history['val_loss'], 'r-', linewidth=2, label='Validation Loss')
    
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Loss')
    ax.set_title('Training History', fontsize=14, fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved training history to {save_path}")
    
    plt.show()
