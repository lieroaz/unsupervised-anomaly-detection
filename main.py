"""
Main entry point for the anomaly detection project.
"""

import argparse
import sys
from pathlib import Path
import torch
import numpy as np
import pandas as pd

from src.config import get_config, MODELS_DIR, METRICS_DIR
from src.utils import set_seed, get_device, setup_logging
from src.preprocessing import prepare_data_for_training, DataPreprocessor
from src.datasets import split_train_val, create_dataloaders
from src.metrics import calculate_metrics, calculate_early_detection_metric, print_metrics_report, find_optimal_threshold, predict_from_scores
from src.classical import IsolationForestDetector, OneClassSVMDetector, LOFDetector
from src.deep_learning import (
    create_lstm_autoencoder,
    create_lstm_vae,
    Trainer,
    AnomalyDetector,
    load_model_for_inference
)


def train_classical_model(args, config, data):
    """Train classical ML model."""
    print(f"\n{'='*80}")
    print(f"Training {args.model.upper()} on {args.dataset}")
    print(f"{'='*80}\n")
    
    # Prepare aggregated features for classical models
    preprocessor = DataPreprocessor(config.data)
    
    # Get normal training data
    train_df = data['train_df']
    normal_train_df = train_df[train_df['anomaly'] == 0]
    
    # Create aggregated features
    train_features, train_labels = preprocessor.create_aggregated_features(
        train_df,
        data['feature_columns'],
        agg_functions=config.classical.aggregation_functions
    )
    
    # Filter only normal samples for training
    normal_mask = train_labels == 0
    train_features_normal = train_features[normal_mask]
    
    # Create test features
    test_features, test_labels = preprocessor.create_aggregated_features(
        data['test_df'],
        data['feature_columns'],
        agg_functions=config.classical.aggregation_functions
    )
    
    # Initialize model
    if args.model == 'isolation_forest':
        model = IsolationForestDetector(config.classical)
    elif args.model == 'ocsvm':
        model = OneClassSVMDetector(config.classical)
    elif args.model == 'lof':
        model = LOFDetector(config.classical)
    else:
        raise ValueError(f"Unknown model: {args.model}")
    
    # Train
    model.fit(train_features_normal)
    
    # Calibrate the decision threshold on training window labels instead of
    # relying on each estimator's default contamination/nu cut-off.
    train_scores = model.score_samples(train_features)
    threshold, calibration_f1 = find_optimal_threshold(train_labels, train_scores, metric='f1')
    test_scores = model.score_samples(test_features)
    test_predictions = predict_from_scores(test_scores, threshold)
    
    # Evaluate
    metrics = calculate_metrics(test_labels, test_predictions, test_scores)
    metrics['threshold'] = threshold
    metrics['calibration_f1'] = calibration_f1
    metrics['predicted_anomaly_rate'] = float(np.mean(test_predictions))
    print_metrics_report(metrics, f"{args.model.upper()} Results")
    
    # Save model
    model_path = MODELS_DIR / f"{args.model}_{args.dataset}.pkl"
    model.save(model_path)
    
    # Save results
    results_df = pd.DataFrame([metrics])
    results_df['model'] = args.model
    results_df['dataset'] = args.dataset
    results_path = METRICS_DIR / f"{args.model}_{args.dataset}_results.csv"
    results_df.to_csv(results_path, index=False)
    print(f"\nResults saved to {results_path}")
    
    return metrics


def train_deep_learning_model(args, config, data, device):
    """Train deep learning model."""
    print(f"\n{'='*80}")
    print(f"Training {args.model.upper()} on {args.dataset}")
    print(f"{'='*80}\n")
    
    # Split train/val
    train_windows, train_labels, train_unit_ids, val_windows, val_labels, val_unit_ids = split_train_val(
        data['train_windows'],
        data['train_labels'],
        data['train_unit_ids'],
        val_split=config.data.val_split,
        random_seed=config.data.random_seed
    )
    
    # Create dataloaders
    if args.model == 'lstm_ae':
        model_config = config.lstm_ae
        model_type = 'autoencoder'
    else:  # lstm_vae
        model_config = config.lstm_vae
        model_type = 'vae'
    
    # Set correct input dimension based on actual number of features
    model_config.input_dim = len(data['feature_columns'])
    
    train_loader, val_loader = create_dataloaders(
        train_windows,
        train_labels,
        train_unit_ids,
        val_windows,
        val_labels,
        val_unit_ids,
        batch_size=model_config.batch_size,
        normal_only=True,
        num_workers=0,
        shuffle=True
    )
    
    # Create model
    seq_len = data['train_windows'].shape[1]
    
    if args.model == 'lstm_ae':
        model = create_lstm_autoencoder(model_config, seq_len, device)
    else:  # lstm_vae
        model = create_lstm_vae(model_config, seq_len, device)
    
    print(f"\nModel created with {sum(p.numel() for p in model.parameters()):,} parameters")
    
    # Create trainer
    trainer = Trainer(model, model_config, device, model_type)
    
    # Train
    history = trainer.train(
        train_loader,
        val_loader,
        save_dir=MODELS_DIR,
        model_name=f"{args.model}_{args.dataset}"
    )
    
    # Load best model for evaluation
    best_model_path = MODELS_DIR / f"{args.model}_{args.dataset}_best.pth"
    model = load_model_for_inference(
        type(model),
        best_model_path,
        model_config,
        seq_len,
        device
    )
    
    # Create anomaly detector
    detector = AnomalyDetector(model, config.inference, device, model_type)
    
    # Calibrate the reconstruction-error threshold on all training window labels.
    from torch.utils.data import DataLoader
    from src.datasets import CMAPSSWindowDataset
    
    train_dataset_for_threshold = CMAPSSWindowDataset(train_windows, train_labels, train_unit_ids)
    train_loader_for_threshold = DataLoader(
        train_dataset_for_threshold,
        batch_size=model_config.batch_size,
        shuffle=False
    )
    
    train_errors, _ = detector.compute_reconstruction_errors(train_loader_for_threshold)
    threshold, calibration_f1 = find_optimal_threshold(train_labels, train_errors, metric='f1')
    detector.threshold = threshold
    print(f"Threshold set to: {threshold:.6f} (calibration F1: {calibration_f1:.4f})")
    
    # Evaluate on test set
    test_dataset = CMAPSSWindowDataset(data['test_windows'], data['test_labels'], data['test_unit_ids'])
    test_loader = DataLoader(test_dataset, batch_size=model_config.batch_size, shuffle=False)
    
    result = detector.predict_with_scores(test_loader, return_latent=True)
    
    # Calculate metrics
    metrics = calculate_metrics(
        data['test_labels'],
        result['predictions'],
        result['scores']
    )
    
    early_metrics = calculate_early_detection_metric(
        data['test_labels'],
        result['predictions'],
        data['test_unit_ids']
    )
    metrics.update(early_metrics)
    metrics['threshold'] = threshold
    metrics['calibration_f1'] = calibration_f1
    metrics['predicted_anomaly_rate'] = float(np.mean(result['predictions']))
    
    print_metrics_report(metrics, f"{args.model.upper()} Results")
    
    # Save results
    results_df = pd.DataFrame([metrics])
    results_df['model'] = args.model
    results_df['dataset'] = args.dataset
    results_path = METRICS_DIR / f"{args.model}_{args.dataset}_results.csv"
    results_df.to_csv(results_path, index=False)
    print(f"\nResults saved to {results_path}")
    
    # Save predictions
    predictions_df = pd.DataFrame({
        'unit_id': data['test_unit_ids'],
        'true_label': data['test_labels'],
        'prediction': result['predictions'],
        'score': result['scores']
    })
    pred_path = METRICS_DIR / f"{args.model}_{args.dataset}_predictions.csv"
    predictions_df.to_csv(pred_path, index=False)
    
    return metrics


def main():
    parser = argparse.ArgumentParser(description='Anomaly Detection in CMAPSS Dataset')
    
    parser.add_argument(
        '--dataset',
        type=str,
        default='FD001',
        choices=['FD001', 'FD002', 'FD003', 'FD004'],
        help='Dataset to use'
    )
    
    parser.add_argument(
        '--model',
        type=str,
        required=True,
        choices=['isolation_forest', 'ocsvm', 'lof', 'lstm_ae', 'lstm_vae'],
        help='Model to train'
    )
    
    parser.add_argument(
        '--seed',
        type=int,
        default=42,
        help='Random seed'
    )
    
    parser.add_argument(
        '--device',
        type=str,
        default='auto',
        choices=['auto', 'cuda', 'cpu'],
        help='Device to use'
    )
    
    parser.add_argument(
        '--epochs',
        type=int,
        default=None,
        help='Number of epochs (for deep learning models)'
    )
    
    parser.add_argument(
        '--batch_size',
        type=int,
        default=None,
        help='Batch size (for deep learning models)'
    )
    
    args = parser.parse_args()
    
    # Set seed
    set_seed(args.seed)
    
    # Get device
    device = get_device(args.device)
    print(f"Using device: {device}")
    
    # Load configuration
    config = get_config(dataset_name=args.dataset)
    
    # Override config with command line arguments
    if args.epochs is not None:
        if hasattr(config, 'lstm_ae'):
            config.lstm_ae.num_epochs = args.epochs
        if hasattr(config, 'lstm_vae'):
            config.lstm_vae.num_epochs = args.epochs
    
    if args.batch_size is not None:
        if hasattr(config, 'lstm_ae'):
            config.lstm_ae.batch_size = args.batch_size
        if hasattr(config, 'lstm_vae'):
            config.lstm_vae.batch_size = args.batch_size
    
    # Prepare data
    print(f"\nPreparing data for {args.dataset}...")
    data = prepare_data_for_training(config.data, args.dataset, return_test=True)
    print(f"Train samples: {len(data['train_windows'])}")
    print(f"Test samples: {len(data['test_windows'])}")
    print(f"Features: {len(data['feature_columns'])}")
    
    # Train model
    if args.model in ['isolation_forest', 'ocsvm', 'lof']:
        metrics = train_classical_model(args, config, data)
    else:
        metrics = train_deep_learning_model(args, config, data, device)
    
    print("\n" + "="*80)
    print("Training completed successfully!")
    print("="*80)


if __name__ == '__main__':
    main()
