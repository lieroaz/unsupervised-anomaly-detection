"""
Configuration module for anomaly detection project.
Contains all hyperparameters, paths, and settings.
"""

import os
from pathlib import Path
from typing import Dict, List, Optional
from dataclasses import dataclass, field


# Project paths
PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
FIGURES_DIR = OUTPUTS_DIR / "figures"
METRICS_DIR = OUTPUTS_DIR / "metrics"
PREDICTIONS_DIR = OUTPUTS_DIR / "predictions"
LATENT_SPACE_DIR = OUTPUTS_DIR / "latent_space"

# Create directories if they don't exist
for dir_path in [MODELS_DIR, FIGURES_DIR, METRICS_DIR, PREDICTIONS_DIR, LATENT_SPACE_DIR]:
    dir_path.mkdir(parents=True, exist_ok=True)


@dataclass
class DataConfig:
    """Data loading and preprocessing configuration."""
    
    # Dataset selection
    dataset_name: str = "FD001"  # FD001, FD002, FD003, FD004
    
    # Column names for CMAPSS dataset
    index_cols: List[str] = field(default_factory=lambda: ["unit_id", "cycle"])
    setting_cols: List[str] = field(default_factory=lambda: ["setting_1", "setting_2", "setting_3"])
    sensor_cols: List[str] = field(default_factory=lambda: [
        "sensor_1", "sensor_2", "sensor_3", "sensor_4", "sensor_5",
        "sensor_6", "sensor_7", "sensor_8", "sensor_9", "sensor_10",
        "sensor_11", "sensor_12", "sensor_13", "sensor_14", "sensor_15",
        "sensor_16", "sensor_17", "sensor_18", "sensor_19", "sensor_20", "sensor_21"
    ])
    
    # RUL and anomaly thresholds
    rul_threshold: int = 30  # Cycles before failure to mark as anomaly
    max_rul: int = 125  # Maximum RUL value for clipping
    
    # Normalization
    normalization_method: str = "standard"  # "standard", "minmax", "robust"
    
    # Sliding window parameters
    window_size: int = 30
    stride: int = 1
    
    # Train/validation split
    val_split: float = 0.2
    
    # Random seed
    random_seed: int = 42


@dataclass
class ClassicalModelConfig:
    """Configuration for classical ML models."""
    
    # Isolation Forest
    isolation_forest_params: Dict = field(default_factory=lambda: {
        "n_estimators": 100,
        "max_samples": "auto",
        "contamination": 0.1,
        "random_state": 42,
        "n_jobs": -1
    })
    
    # One-Class SVM
    ocsvm_params: Dict = field(default_factory=lambda: {
        "kernel": "rbf",
        "gamma": "scale",
        "nu": 0.1
    })
    
    # Local Outlier Factor
    lof_params: Dict = field(default_factory=lambda: {
        "n_neighbors": 200,
        "contamination": 0.1,
        "novelty": True,
        "n_jobs": -1
    })
    
    # Feature engineering for classical models
    use_aggregated_features: bool = True
    aggregation_functions: List[str] = field(default_factory=lambda: [
        "mean", "std", "min", "max", "median", "skew", "kurtosis"
    ])


@dataclass
class LSTMAutoEncoderConfig:
    """Configuration for LSTM Autoencoder."""
    
    # Architecture
    input_dim: int = 21  # Number of sensors (will be set dynamically)
    hidden_size: int = 128
    num_layers: int = 2
    latent_dim: int = 32
    dropout: float = 0.2
    bidirectional: bool = False
    
    # Training
    batch_size: int = 64
    learning_rate: float = 0.001
    num_epochs: int = 100
    weight_decay: float = 1e-5
    
    # Early stopping
    patience: int = 15
    min_delta: float = 1e-4
    
    # Learning rate scheduler
    use_scheduler: bool = True
    scheduler_factor: float = 0.5
    scheduler_patience: int = 5
    scheduler_min_lr: float = 1e-6
    
    # Loss function
    loss_function: str = "mse"  # "mse", "mae", "huber"
    
    # Device
    device: str = "cuda"  # "cuda", "cpu", "auto"
    
    # Checkpointing
    save_best_only: bool = True
    checkpoint_frequency: int = 5  # Save every N epochs


@dataclass
class LSTMVAEConfig:
    """Configuration for LSTM Variational Autoencoder."""
    
    # Architecture
    input_dim: int = 21
    hidden_size: int = 128
    num_layers: int = 2
    latent_dim: int = 32
    dropout: float = 0.2
    bidirectional: bool = False
    
    # VAE-specific
    beta: float = 1.0  # Weight for KL divergence
    beta_annealing: bool = True
    beta_start: float = 0.0
    beta_end: float = 1.0
    beta_annealing_epochs: int = 20
    
    # Training
    batch_size: int = 64
    learning_rate: float = 0.001
    num_epochs: int = 100
    weight_decay: float = 1e-5
    
    # Early stopping
    patience: int = 15
    min_delta: float = 1e-4
    
    # Learning rate scheduler
    use_scheduler: bool = True
    scheduler_factor: float = 0.5
    scheduler_patience: int = 5
    scheduler_min_lr: float = 1e-6
    
    # Device
    device: str = "cuda"
    
    # Checkpointing
    save_best_only: bool = True
    checkpoint_frequency: int = 5


@dataclass
class InferenceConfig:
    """Configuration for inference and anomaly detection."""
    
    # Threshold selection strategy
    threshold_strategy: str = "percentile"  # "percentile", "fixed", "adaptive"
    threshold_percentile: float = 80.0  # For percentile strategy (optimized via sweep)
    fixed_threshold: Optional[float] = None  # For fixed strategy
    
    # Anomaly detection
    smoothing_window: int = 5  # Smooth reconstruction errors
    min_anomaly_duration: int = 3  # Minimum consecutive anomalies
    
    # Early detection metric
    early_detection_window: int = 10  # Cycles to look back for early detection
    
    # Reconstruction error mode
    error_mode: str = "tail_only"  # "full_window", "tail_only", "weighted_tail"
    tail_error_timesteps: int = 3  # Number of last timesteps for tail/weighted modes
    tail_weight_scale: float = 3.0  # Max weight for weighted_tail mode (min=1.0)


@dataclass
class VisualizationConfig:
    """Configuration for visualization."""
    
    # Figure settings
    figure_dpi: int = 300
    figure_format: str = "png"  # "png", "pdf", "svg"
    style: str = "seaborn-v0_8-darkgrid"
    
    # Colors
    color_normal: str = "#2ecc71"
    color_anomaly: str = "#e74c3c"
    color_threshold: str = "#f39c12"
    
    # Dimensionality reduction
    use_pca: bool = True
    use_tsne: bool = True
    use_umap: bool = True
    
    tsne_perplexity: int = 30
    tsne_n_iter: int = 1000
    
    umap_n_neighbors: int = 15
    umap_min_dist: float = 0.1


@dataclass
class ExperimentConfig:
    """Main experiment configuration."""
    
    # Experiment name
    experiment_name: str = "cmapss_anomaly_detection"
    
    # Sub-configurations
    data: DataConfig = field(default_factory=DataConfig)
    classical: ClassicalModelConfig = field(default_factory=ClassicalModelConfig)
    lstm_ae: LSTMAutoEncoderConfig = field(default_factory=LSTMAutoEncoderConfig)
    lstm_vae: LSTMVAEConfig = field(default_factory=LSTMVAEConfig)
    inference: InferenceConfig = field(default_factory=InferenceConfig)
    visualization: VisualizationConfig = field(default_factory=VisualizationConfig)
    
    # Models to train
    models_to_train: List[str] = field(default_factory=lambda: [
        "isolation_forest", "ocsvm", "lof", "lstm_ae", "lstm_vae"
    ])
    
    # Logging
    verbose: bool = True
    log_interval: int = 10  # Log every N batches
    
    def __post_init__(self):
        """Update input dimensions based on data configuration."""
        num_features = len(self.data.sensor_cols) + len(self.data.setting_cols)
        self.lstm_ae.input_dim = num_features
        self.lstm_vae.input_dim = num_features


# Default configuration instance
DEFAULT_CONFIG = ExperimentConfig()


def get_config(dataset_name: str = "FD001", **kwargs) -> ExperimentConfig:
    """
    Get configuration with optional overrides.
    
    Args:
        dataset_name: Name of the dataset (FD001, FD002, FD003, FD004)
        **kwargs: Additional configuration overrides
        
    Returns:
        ExperimentConfig instance
    """
    config = ExperimentConfig()
    config.data.dataset_name = dataset_name
    
    # Apply any additional overrides
    for key, value in kwargs.items():
        if hasattr(config, key):
            setattr(config, key, value)
    
    return config


def save_config(config: ExperimentConfig, filepath: Path) -> None:
    """
    Save configuration to file.
    
    Args:
        config: Configuration to save
        filepath: Path to save configuration
    """
    import json
    from dataclasses import asdict
    
    with open(filepath, 'w') as f:
        json.dump(asdict(config), f, indent=2)


def load_config(filepath: Path) -> ExperimentConfig:
    """
    Load configuration from file.
    
    Args:
        filepath: Path to configuration file
        
    Returns:
        ExperimentConfig instance
    """
    import json
    
    with open(filepath, 'r') as f:
        config_dict = json.load(f)
    
    # Reconstruct nested dataclasses
    data_config = DataConfig(**config_dict['data'])
    classical_config = ClassicalModelConfig(**config_dict['classical'])
    lstm_ae_config = LSTMAutoEncoderConfig(**config_dict['lstm_ae'])
    lstm_vae_config = LSTMVAEConfig(**config_dict['lstm_vae'])
    inference_config = InferenceConfig(**config_dict['inference'])
    viz_config = VisualizationConfig(**config_dict['visualization'])
    
    config = ExperimentConfig(
        experiment_name=config_dict['experiment_name'],
        data=data_config,
        classical=classical_config,
        lstm_ae=lstm_ae_config,
        lstm_vae=lstm_vae_config,
        inference=inference_config,
        visualization=viz_config,
        models_to_train=config_dict['models_to_train'],
        verbose=config_dict['verbose'],
        log_interval=config_dict['log_interval']
    )
    
    return config
