"""
Source package initialization.
"""

from .config import (
    DataConfig,
    ClassicalModelConfig,
    LSTMAutoEncoderConfig,
    LSTMVAEConfig,
    InferenceConfig,
    VisualizationConfig,
    ExperimentConfig,
    get_config,
    DEFAULT_CONFIG
)

from .utils import (
    set_seed,
    setup_logging,
    get_device,
    count_parameters,
    EarlyStopping,
    AverageMeter
)

from .preprocessing import (
    CMAPSSDataLoader,
    DataPreprocessor,
    prepare_data_for_training
)

from .datasets import (
    CMAPSSWindowDataset,
    CMAPSSNormalDataset,
    create_dataloaders,
    split_train_val
)

from .metrics import (
    calculate_metrics,
    calculate_early_detection_metric,
    find_optimal_threshold,
    print_metrics_report
)

from .visualization import (
    plot_sensor_trajectories,
    plot_correlation_matrix,
    plot_rul_distribution,
    plot_latent_space_2d,
    plot_reconstruction_errors,
    plot_roc_curve,
    plot_precision_recall_curve,
    plot_confusion_matrix,
    plot_model_comparison,
    plot_training_history
)

__all__ = [
    # Config
    'DataConfig',
    'ClassicalModelConfig',
    'LSTMAutoEncoderConfig',
    'LSTMVAEConfig',
    'InferenceConfig',
    'VisualizationConfig',
    'ExperimentConfig',
    'get_config',
    'DEFAULT_CONFIG',
    
    # Utils
    'set_seed',
    'setup_logging',
    'get_device',
    'count_parameters',
    'EarlyStopping',
    'AverageMeter',
    
    # Preprocessing
    'CMAPSSDataLoader',
    'DataPreprocessor',
    'prepare_data_for_training',
    
    # Datasets
    'CMAPSSWindowDataset',
    'CMAPSSNormalDataset',
    'create_dataloaders',
    'split_train_val',
    
    # Metrics
    'calculate_metrics',
    'calculate_early_detection_metric',
    'find_optimal_threshold',
    'print_metrics_report',
    
    # Visualization
    'plot_sensor_trajectories',
    'plot_correlation_matrix',
    'plot_rul_distribution',
    'plot_latent_space_2d',
    'plot_reconstruction_errors',
    'plot_roc_curve',
    'plot_precision_recall_curve',
    'plot_confusion_matrix',
    'plot_model_comparison',
    'plot_training_history'
]
