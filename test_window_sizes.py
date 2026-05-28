"""
Test window sizes 15, 20, 30 with optimized tail-only settings.
Use best tail_k=3 and threshold_percentile=80 from optimization.
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, precision_recall_curve, average_precision_score

project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

from src.config import DataConfig, LSTMAutoEncoderConfig, InferenceConfig
from src.preprocessing import prepare_data_for_training
from src.datasets import CMAPSSWindowDataset
from src.deep_learning import load_model_for_inference, AnomalyDetector, LSTMAutoEncoder, Trainer
from src.metrics import calculate_metrics
from src.utils import get_device, set_seed
from torch.utils.data import DataLoader
import torch
import warnings
warnings.filterwarnings('ignore')

print("=" * 80)
print("TESTING WINDOW SIZES 15, 20, 30")
print("Optimized settings: tail_k=3, threshold_percentile=80")
print("=" * 80)

# Set seed for reproducibility
set_seed(42)

device = get_device('cpu')
print(f"Using device: {device}")

# Optimized parameters from tail size optimization
tail_k = 3
threshold_percentile = 80.0

# Window sizes to test
window_sizes = [15, 20, 30]

# Store results
results = []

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
    model_config.num_epochs = 10  # Reduced for quicker window size comparison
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
    
    # Train LSTM AE model for 10 epochs (more thorough than previous 5)
    print(f"\nTraining LSTM AE for 10 epochs with window_size={window_size}...")
    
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
        model_name=f"lstm_ae_FD001_ws{window_size}_final"
    )
    
    # Load the best model
    best_model_path = Path("models") / f"lstm_ae_FD001_ws{window_size}_final_best.pth"
    if best_model_path.exists():
        model = load_model_for_inference(
            LSTMAutoEncoder,
            best_model_path,
            model_config,
            seq_len,
            device
        )
        print(f"Loaded best model from {best_model_path}")
    else:
        # If best checkpoint not found, use the last model
        last_model_path = Path("models") / f"lstm_ae_FD001_ws{window_size}_final_last.pth"
        if last_model_path.exists():
            model = load_model_for_inference(
                LSTMAutoEncoder,
                last_model_path,
                model_config,
                seq_len,
                device
            )
            print(f"Loaded last model from {last_model_path}")
        else:
            print("Warning: No checkpoint found, using current model state.")
    
    # Create anomaly detector with optimized settings
    inference_cfg = InferenceConfig(
        error_mode='tail_only',
        tail_error_timesteps=tail_k,
        tail_weight_scale=3.0,
        threshold_strategy='percentile',
        threshold_percentile=threshold_percentile
    )
    detector = AnomalyDetector(model, inference_cfg, device, 'autoencoder')
    
    # Compute train errors on NORMAL only (for threshold fitting)
    train_errors, _ = detector.compute_reconstruction_errors(normal_train_loader)
    print(f"Train normal errors: mean={train_errors.mean():.6f}, std={train_errors.std():.6f}")
    
    # Compute test errors
    test_errors, _ = detector.compute_reconstruction_errors(test_loader)
    print(f"Test errors: mean={test_errors.mean():.6f}, std={test_errors.std():.6f}")
    
    # Separate test errors by label
    test_normal_errors = test_errors[data['test_labels'] == 0]
    test_anomaly_errors = test_errors[data['test_labels'] == 1]
    print(f"Test normal: mean={test_normal_errors.mean():.6f}, std={test_normal_errors.std():.6f}")
    print(f"Test anomaly: mean={test_anomaly_errors.mean():.6f}, std={test_anomaly_errors.std():.6f}")
    
    # Compute threshold
    threshold = np.percentile(train_errors, threshold_percentile)
    print(f"Threshold (percentile={threshold_percentile}): {threshold:.6f}")
    
    # Predict
    predictions = (test_errors > threshold).astype(int)
    
    # Metrics
    tp = np.sum((predictions == 1) & (data['test_labels'] == 1))
    fp = np.sum((predictions == 1) & (data['test_labels'] == 0))
    tn = np.sum((predictions == 0) & (data['test_labels'] == 0))
    fn = np.sum((predictions == 0) & (data['test_labels'] == 1))
    
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall + 1e-10) if (precision + recall) > 0 else 0.0
    accuracy = (tp + tn) / (tp + tn + fp + fn) if (tp + tn + fp + fn) > 0 else 0.0
    
    # ROC-AUC and PR-AUC (threshold independent)
    roc_auc = roc_auc_score(data['test_labels'], test_errors)
    precision_curve, recall_curve, _ = precision_recall_curve(data['test_labels'], test_errors)
    pr_auc = average_precision_score(data['test_labels'], test_errors)
    
    print(f"\nResults for window_size={window_size}:")
    print(f"  Precision: {precision:.4f}")
    print(f"  Recall:    {recall:.4f}")
    print(f"  F1-Score:  {f1:.4f}")
    print(f"  Accuracy:  {accuracy:.4f}")
    print(f"  ROC-AUC:   {roc_auc:.4f}")
    print(f"  PR-AUC:    {pr_auc:.4f}")
    print(f"  TP: {tp}, FP: {fp}, TN: {tn}, FN: {fn}")
    
    results.append({
        'window_size': window_size,
        'tail_k': tail_k,
        'threshold_percentile': threshold_percentile,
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
    
    # Clean up temporary model files
    for f in Path("models").glob(f"lstm_ae_FD001_ws{window_size}_final*"):
        try:
            f.unlink()
        except:
            pass

# Compare results
print("\n" + "="*80)
print("WINDOW SIZE COMPARISON RESULTS (Optimized Settings)")
print("="*80)
results_df = pd.DataFrame(results)
print(results_df[['window_size', 'precision', 'recall', 'f1', 'accuracy', 'roc_auc', 'pr_auc']].to_string(index=False))

# Find best window size by F1
best_row = results_df.loc[results_df['f1'].idxmax()]
print(f"\nBest window size by F1: {best_row['window_size']}")
print(best_row.to_string())

# Save results
results_df.to_csv('outputs/metrics/window_size_final_test.csv', index=False)
print("\nSaved: outputs/metrics/window_size_final_test.csv")

# Plot
import matplotlib.pyplot as plt
fig, axes = plt.subplots(2, 2, figsize=(10, 8))

# F1 vs window size
ax = axes[0, 0]
ax.plot(results_df['window_size'], results_df['f1'], 'o-', linewidth=2, markersize=8)
ax.set_xlabel('Window Size')
ax.set_ylabel('F1 Score')
ax.set_title('F1 vs Window Size (tail_k=3, percentile=80)')
ax.grid(True, alpha=0.3)

# Precision-Recall
ax = axes[0, 1]
for _, row in results_df.iterrows():
    ax.scatter(row['recall'], row['precision'], s=100, label=f'window_size={int(row["window_size"])}')
ax.set_xlabel('Recall')
ax.set_ylabel('Precision')
ax.set_title('Precision-Recall Tradeoff')
ax.legend()
ax.grid(True, alpha=0.3)

# ROC-AUC vs window size
ax = axes[1, 0]
ax.plot(results_df['window_size'], results_df['roc_auc'], 's-', linewidth=2, markersize=8, color='green')
ax.set_xlabel('Window Size')
ax.set_ylabel('ROC-AUC')
ax.set_title('ROC-AUC vs Window Size')
ax.grid(True, alpha=0.3)

# PR-AUC vs window size
ax = axes[1, 1]
ax.plot(results_df['window_size'], results_df['pr_auc'], 'd-', linewidth=2, markersize=8, color='brown')
ax.set_xlabel('Window Size')
ax.set_ylabel('PR-AUC')
ax.set_title('PR-AUC vs Window Size')
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('outputs/figures/window_size_final_test.png', dpi=150, bbox_inches='tight')
print("Saved: outputs/figures/window_size_final_test.png")

print("\nDone.")