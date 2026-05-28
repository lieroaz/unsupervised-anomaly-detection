"""
Visualize reconstruction error over time (cycles) for selected engines.
Shows how error increases before failure.
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import torch
from src.config import get_config
from src.preprocessing import prepare_data_for_training
from src.datasets import CMAPSSWindowDataset
from src.deep_learning import load_model_for_inference, AnomalyDetector, LSTMAutoEncoder
from torch.utils.data import DataLoader

def visualize_engine_errors(engine_ids=[1, 2, 3, 4, 5], window_size=30, tail_k=3):
    # Load config and data
    config = get_config('FD001')
    config.data.window_size = window_size
    data = prepare_data_for_training(config.data, 'FD001', return_test=True)
    
    print(f"Number of features in data: {len(data['feature_columns'])}")
    print(f"Feature columns: {data['feature_columns']}")
    
    # Load trained model
    device = torch.device('cpu')
    # Get actual input dimension from data
    actual_input_dim = len(data['feature_columns'])
    print(f"Actual input dimension: {actual_input_dim}")
    
    # Create config with correct input dimension
    model_config = config.lstm_ae
    model_config.input_dim = actual_input_dim
    model = load_model_for_inference(
        LSTMAutoEncoder,
        'models/lstm_ae_FD001_best.pth',
        model_config,
        window_size,
        device
    )
    
    # Create detector with tail_only mode
    inference_cfg = config.inference
    inference_cfg.error_mode = 'tail_only'
    inference_cfg.tail_error_timesteps = tail_k
    detector = AnomalyDetector(model, inference_cfg, device, 'autoencoder')
    
    # Get test data for specific engines
    test_windows = data['test_windows']
    test_labels = data['test_labels']
    test_unit_ids = data['test_unit_ids']
    
    # Find indices for each engine
    engine_indices = {}
    for eid in engine_ids:
        idxs = np.where(test_unit_ids == eid)[0]
        if len(idxs) > 0:
            engine_indices[eid] = idxs
    
    # Compute errors for all test windows
    test_dataset = CMAPSSWindowDataset(test_windows, test_labels, test_unit_ids)
    test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False)
    errors, _ = detector.compute_reconstruction_errors(test_loader)
    
    # Plot each engine
    fig, axes = plt.subplots(len(engine_indices), 1, figsize=(12, 4*len(engine_indices)))
    if len(engine_indices) == 1:
        axes = [axes]
    
    for idx, (eid, indices) in enumerate(engine_indices.items()):
        ax = axes[idx]
        engine_errors = errors[indices]
        cycles = np.arange(len(engine_errors)) + 1  # Assuming cycles start at 1 for each engine
        
        # Get true labels for this engine
        engine_labels = test_labels[indices]
        
        # Plot reconstruction error
        ax.plot(cycles, engine_errors, 'b-', linewidth=2, label='Reconstruction Error')
        
        # Mark anomaly points (true failures)
        anomaly_cycles = cycles[engine_labels == 1]
        if len(anomaly_cycles) > 0:
            anomaly_errors = engine_errors[engine_labels == 1]
            ax.scatter(anomaly_cycles, anomaly_errors, color='red', s=50, zorder=5, label='True Failure')
        
        # Mark threshold
        threshold = np.percentile(errors[test_labels == 0], 80.0)  # Using 80th percentile from config
        ax.axhline(y=threshold, color='orange', linestyle='--', label=f'Threshold (80th percentile)')
        
        ax.set_title(f'Engine {eid} - Reconstruction Error over Cycles')
        ax.set_xlabel('Cycle')
        ax.set_ylabel('Reconstruction Error')
        ax.legend()
        ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('outputs/figures/temporal_error_analysis.png', dpi=150, bbox_inches='tight')
    print("Saved temporal error visualization to outputs/figures/temporal_error_analysis.png")
    plt.show()

if __name__ == '__main__':
    visualize_engine_errors()