"""
Optimize tail size for tail_only error mode.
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
from src.deep_learning import load_model_for_inference, AnomalyDetector, LSTMAutoEncoder
from src.metrics import calculate_metrics
from src.utils import get_device
from torch.utils.data import DataLoader

print("=" * 80)
print("TAIL SIZE OPTIMIZATION")
print("=" * 80)

data_config = DataConfig()
model_config = LSTMAutoEncoderConfig()
device = get_device('cpu')

# Load data
data = prepare_data_for_training(data_config, 'FD001', return_test=True)
model_config.input_dim = len(data['feature_columns'])
seq_len = data['train_windows'].shape[1]

# Load model (trained for 5 epochs)
model = load_model_for_inference(
    LSTMAutoEncoder,
    Path("models/lstm_ae_FD001_best.pth"),
    model_config, seq_len, device
)

# Create datasets
normal_mask = data['train_labels'] == 0
normal_train_ds = CMAPSSWindowDataset(
    data['train_windows'][normal_mask],
    data['train_labels'][normal_mask],
    data['train_unit_ids'][normal_mask]
)
normal_train_loader = DataLoader(normal_train_ds, batch_size=64, shuffle=False)

test_ds = CMAPSSWindowDataset(
    data['test_windows'], data['test_labels'], data['test_unit_ids']
)
test_loader = DataLoader(test_ds, batch_size=64, shuffle=False)

window_size = data_config.window_size
test_df = data['test_df']
test_labels = data['test_labels']
test_unit_ids = data['test_unit_ids']

# Tail sizes to test
tail_sizes = [3, 4, 5, 7]
percentiles = [50, 55, 60, 66, 70, 75, 80]

results = []

for tail_k in tail_sizes:
    print(f"\nTesting tail_only_k{tail_k}...")
    
    # Configure detector
    inference_cfg = InferenceConfig(
        error_mode='tail_only',
        tail_error_timesteps=tail_k,
        tail_weight_scale=3.0,
        threshold_strategy='percentile',
        threshold_percentile=66.0  # will be overridden in inner loop
    )
    detector = AnomalyDetector(model, inference_cfg, device, 'autoencoder')
    
    # Compute train errors on NORMAL only (for threshold fitting)
    train_errors, _ = detector.compute_reconstruction_errors(normal_train_loader)
    
    # Compute test errors (once per tail size)
    test_errors, _ = detector.compute_reconstruction_errors(test_loader)
    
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
        
        results.append({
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

# Convert to DataFrame for easy viewing
results_df = pd.DataFrame(results)

# Find best F1
best_f1_row = results_df.loc[results_df['f1'].idxmax()]
print("\n" + "=" * 80)
print("TAIL SIZE OPTIMIZATION RESULTS")
print("=" * 80)
print(results_df[['tail_k', 'percentile', 'precision', 'recall', 'f1', 'roc_auc', 'tp', 'fp']].to_string(index=False))
print("\nBest F1:")
print(best_f1_row.to_string())

# Save results
results_df.to_csv('outputs/metrics/tail_size_optimization.csv', index=False)
print("\nSaved: outputs/metrics/tail_size_optimization.csv")

# Plot
import matplotlib.pyplot as plt
fig, axes = plt.subplots(2, 2, figsize=(12, 10))

# F1 vs tail size for different percentiles
ax = axes[0, 0]
for p in percentiles:
    subset = results_df[results_df['percentile'] == p]
    ax.plot(subset['tail_k'], subset['f1'], 'o-', label=f'pct={p}')
ax.set_xlabel('Tail Size (K)')
ax.set_ylabel('F1 Score')
ax.set_title('F1 vs Tail Size')
ax.legend()
ax.grid(True, alpha=0.3)

# Precision vs Recall for best configuration
ax = axes[0, 1]
best_config = results_df.loc[results_df['f1'].idxmax()]
ax.scatter(best_config['recall'], best_config['precision'], s=100, c='red', marker='*', label='Best F1')
ax.plot(results_df['recall'], results_df['precision'], 'b-', alpha=0.3)
ax.set_xlabel('Recall')
ax.set_ylabel('Precision')
ax.set_title('Precision-Recall Tradeoff')
ax.legend()
ax.grid(True, alpha=0.3)

# ROC-AUC vs tail size
ax = axes[1, 0]
for p in percentiles:
    subset = results_df[results_df['percentile'] == p]
    ax.plot(subset['tail_k'], subset['roc_auc'], 'o-', label=f'pct={p}')
ax.set_xlabel('Tail Size (K)')
ax.set_ylabel('ROC-AUC')
ax.set_title('ROC-AUC vs Tail Size')
ax.legend()
ax.grid(True, alpha=0.3)

# PR-AUC vs tail size
ax = axes[1, 1]
for p in percentiles:
    subset = results_df[results_df['percentile'] == p]
    ax.plot(subset['tail_k'], subset['pr_auc'], 'o-', label=f'pct={p}')
ax.set_xlabel('Tail Size (K)')
ax.set_ylabel('PR-AUC')
ax.set_title('PR-AUC vs Tail Size')
ax.legend()
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('outputs/figures/tail_size_optimization.png', dpi=150, bbox_inches='tight')
print("Saved: outputs/figures/tail_size_optimization.png")

print("\nDone.")