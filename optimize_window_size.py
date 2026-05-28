"""
Optimize window size for LSTM Autoencoder with tail_only error mode.
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, precision_recall_curve, average_precision_score

project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

from src.config import DataConfig, LSTMAutoEncoderConfig, InferenceConfig, ExperimentConfig
from src.preprocessing import prepare_data_for_training
from src.datasets import CMAPSSWindowDataset
from src.deep_learning import load_model_for_inference, AnomalyDetector, LSTMAutoEncoder, Trainer
from src.metrics import calculate_metrics
from src.utils import get_device, set_seed
from torch.utils.data import DataLoader
import torch

print("=" * 80)
print("WINDOW SIZE OPTIMIZATION")
print("=" * 80)

# Set seed for reproducibility
set_seed(42)

device = get_device('cpu')
print(f"Using device: {device}")

# Window sizes to test
window_sizes = [15, 20, 30]
# Tail sizes to test (from previous optimization)
tail_sizes = [3, 4, 5, 7]
# Threshold percentiles to test
percentiles = [50, 55, 60, 66, 70, 75, 80]

# Store results for each window size
all_results = {}

for window_size in window_sizes:
    print(f"\n{'='*60}")
    print(f"Testing window_size = {window_size}")
    print(f"{'='*60}")
    
    # Update data config
    data_config = DataConfig()
    data_config.window_size = window_size
    
    # Prepare data
    data = prepare_data_for_training(data_config, 'FD001', return_test=True)
    
    # Update model config
    model_config = LSTMAutoEncoderConfig()
    model_config.input_dim = len(data['feature_columns'])
    seq_len = data['train_windows'].shape[1]  # should equal window_size
    print(f"Sequence length: {seq_len}")
    print(f"Number of normal training samples: {np.sum(data['train_labels'] == 0)}")
    print(f"Number of test samples: {len(data['test_windows'])}")
    
    # Create datasets for threshold computation (normal only)
    normal_mask = data['train_labels'] == 0
    normal_train_ds = CMAPSSWindowDataset(
        data['train_windows'][normal_mask],
        data['train_labels'][normal_mask],
        data['train_unit_ids'][normal_mask]
    )
    normal_train_loader = DataLoader(normal_train_ds, batch_size=64, shuffle=False)
    
    # Create test dataset
    test_ds = CMAPSSWindowDataset(
        data['test_windows'], data['test_labels'], data['test_unit_ids']
    )
    test_loader = DataLoader(test_ds, batch_size=64, shuffle=False)
    
    # Train LSTM AE model for 5 epochs (quick training for comparison)
    print(f"\nTraining LSTM AE for 5 epochs with window_size={window_size}...")
    
    # Create model
    model = LSTMAutoEncoder(model_config, seq_len)
    model = model.to(device)
    
    # Create trainer
    trainer = Trainer(model, model_config, device, 'autoencoder')
    
    # Train
    history = trainer.train(
        normal_train_loader,  # train on normal data only
        normal_train_loader,  # validate on normal data only (quick and dirty)
        save_dir=Path("models"),
        model_name=f"lstm_ae_FD001_ws{window_size}_temp"
    )
    
    # Load the best model (last epoch since we didn't save best)
    best_model_path = Path("models") / f"lstm_ae_FD001_ws{window_size}_temp_last.pth"
    if best_model_path.exists():
        model = load_model_for_inference(
            LSTMAutoEncoder,
            best_model_path,
            model_config,
            seq_len,
            device
        )
    else:
        # If last checkpoint not found, use the model as is (from last epoch)
        print("Warning: Last checkpoint not found, using current model state.")
    
    # Create anomaly detector
    detector = AnomalyDetector(model, InferenceConfig(), device, 'autoencoder')
    
    # Compute train errors on NORMAL only (for threshold fitting)
    train_errors, _ = detector.compute_reconstruction_errors(normal_train_loader)
    print(f"Train normal errors: mean={train_errors.mean():.6f}, std={train_errors.std():.6f}")
    
    # Compute test errors (we will recompute for each tail size, but we can compute once per tail size)
    # We'll loop over tail sizes and compute test errors for each
    
    window_results = []
    
    for tail_k in tail_sizes:
        print(f"\n  Testing tail_only_k{tail_k}...")
        
        # Configure detector for this tail size
        inference_cfg = InferenceConfig(
            error_mode='tail_only',
            tail_error_timesteps=tail_k,
            tail_weight_scale=3.0,
            threshold_strategy='percentile',
            threshold_percentile=66.0  # placeholder
        )
        # We need to create a new detector with this config because error_mode affects error computation
        detector_tail = AnomalyDetector(model, inference_cfg, device, 'autoencoder')
        
        # Compute test errors for this tail size
        test_errors, _ = detector_tail.compute_reconstruction_errors(test_loader)
        
        # Separate test errors by label
        test_normal_errors = test_errors[test_labels == 0]
        test_anomaly_errors = test_errors[test_labels == 1]
        
        # Sweep threshold percentiles
        for p in percentiles:
            threshold = np.percentile(train_errors, p)
            
            # Predict
            predictions = (test_errors > threshold).astype(int)
            
            # Metrics
            tp = np.sum((predictions == 1) & (test_labels == 1))
            fp = np.sum((predictions == 1) & (test_labels == 0))
            tn = np.sum((predictions == 0) & (test_labels == 0))
            fn = np.sum((predictions == 0) & (test_labels == 1))
            
            precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            f1 = 2 * precision * recall / (precision + recall + 1e-10) if (precision + recall) > 0 else 0.0
            accuracy = (tp + tn) / (tp + tn + fp + fn) if (tp + tn + fp + fn) > 0 else 0.0
            
            # ROC-AUC and PR-AUC (threshold independent)
            roc_auc = roc_auc_score(test_labels, test_errors)
            precision_curve, recall_curve, _ = precision_recall_curve(test_labels, test_errors)
            pr_auc = average_precision_score(test_labels, test_errors)
            
            window_results.append({
                'window_size': window_size,
                'tail_k': tail_k,
                'percentile': p,
                'threshold': threshold,
                'precision': precision,
                'recall': recall,
                'f1': f1,
                'accuracy': accuracy,
                'roc_auc': roc_auc,
                'pr_auc': pr_auc,
                'tp': tp,
                'fp': fp,
                'tn': tn,
                'fn': fn
            })
    
    # Store results for this window size
    all_results[window_size] = pd.DataFrame(window_results)
    
    # Find best F1 for this window size
    best_f1_row = all_results[window_size].loc[all_results[window_size]['f1'].idxmax()]
    print(f"\nBest F1 for window_size={window_size}:")
    print(best_f1_row.to_string())
    
    # Clean up temporary model files
    temp_model_path = Path("models") / f"lstm_ae_FD001_ws{window_size}_temp*"
    for f in Path("models").glob(f"lstm_ae_FD001_ws{window_size}_temp*"):
        try:
            f.unlink()
        except:
            pass

# Combine all results
results_df = pd.concat(all_results.values(), ignore_index=True)

# Find overall best F1
best_overall_row = results_df.loc[results_df['f1'].idxmax()]
print("\n" + "="*80)
print("OVERALL BEST CONFIGURATION ACROSS ALL WINDOW SIZES")
print("="*80)
print(best_overall_row.to_string())

# Save results
results_df.to_csv('outputs/metrics/window_size_optimization.csv', index=False)
print("\nSaved: outputs/metrics/window_size_optimization.csv")

# Plot
import matplotlib.pyplot as plt
fig, axes = plt.subplots(2, 2, figsize=(12, 10))

# F1 vs window size for best tail size and percentile (we'll show the best for each window size)
ax = axes[0, 0]
best_per_window = results_df.loc[results_df.groupby('window_size')['f1'].idxmax()]
ax.plot(best_per_window['window_size'], best_per_window['f1'], 'o-', linewidth=2, markersize=8)
ax.set_xlabel('Window Size')
ax.set_ylabel('Best F1 Score')
ax.set_title('Best F1 vs Window Size')
ax.grid(True, alpha=0.3)

# F1 vs tail size for each window size (showing lines for each window size)
ax = axes[0, 1]
for ws in window_sizes:
    subset = results_df[results_df['window_size'] == ws]
    # For each window size, show the best percentile for each tail size
    best_per_tail = subset.loc[subset.groupby('tail_k')['f1'].idxmax()]
    ax.plot(best_per_tail['tail_k'], best_per_tail['f1'], 'o-', label=f'window_size={ws}')
ax.set_xlabel('Tail Size (K)')
ax.set_ylabel('Best F1 Score (over percentiles)')
ax.set_title('F1 vs Tail Size for each Window Size')
ax.legend()
ax.grid(True, alpha=0.3)

# ROC-AUC vs window size
ax = axes[1, 0]
ax.plot(best_per_window['window_size'], best_per_window['roc_auc'], 's-', linewidth=2, markersize=8, color='green')
ax.set_xlabel('Window Size')
ax.set_ylabel('ROC-AUC')
ax.set_title('ROC-AUC vs Window Size (best config per window size)')
ax.grid(True, alpha=0.3)

# PR-AUC vs window size
ax = axes[1, 1]
ax.plot(best_per_window['window_size'], best_per_window['pr_auc'], 'd-', linewidth=2, markersize=8, color='brown')
ax.set_xlabel('Window Size')
ax.set_ylabel('PR-AUC')
ax.set_title('PR-AUC vs Window Size (best config per window size)')
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('outputs/figures/window_size_optimization.png', dpi=150, bbox_inches='tight')
print("Saved: outputs/figures/window_size_optimization.png")

print("\nDone.")