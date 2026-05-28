"""
Threshold percentile sweep for tail_only_k5 error mode.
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
print("THRESHOLD PERCENTILE SWEEP FOR tail_only_k5")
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

# Use tail_only_k5 mode
inference_cfg = InferenceConfig(
    error_mode='tail_only',
    tail_error_timesteps=5,
    tail_weight_scale=3.0,
    threshold_strategy='percentile',
    threshold_percentile=95.0  # will be overridden in the loop
)
detector = AnomalyDetector(model, inference_cfg, device, 'autoencoder')

# Compute train errors on NORMAL only (for threshold fitting)
train_errors, _ = detector.compute_reconstruction_errors(normal_train_loader)
print(f"Train normal errors: mean={train_errors.mean():.6f}, std={train_errors.std():.6f}")

# Compute test errors (once, since threshold doesn't affect error computation)
test_errors, _ = detector.compute_reconstruction_errors(test_loader)
print(f"Test errors: mean={test_errors.mean():.6f}, std={test_errors.std():.6f}")

# Separate test errors by label
test_normal_errors = test_errors[test_labels == 0]
test_anomaly_errors = test_errors[test_labels == 1]
print(f"Test normal: mean={test_normal_errors.mean():.6f}, std={test_normal_errors.std():.6f}")
print(f"Test anomaly: mean={test_anomaly_errors.mean():.6f}, std={test_anomaly_errors.std():.6f}")

# Sweep threshold percentile from 50 to 99
percentiles = list(range(50, 100))
results = []

for p in percentiles:
    # Compute threshold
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
print("THRESHOLD SWEEP RESULTS")
print("=" * 80)
print(results_df[['percentile', 'threshold', 'precision', 'recall', 'f1', 'roc_auc', 'pr_auc', 'tp', 'fp']].to_string(index=False))
print("\nBest F1:")
print(best_f1_row.to_string())

# Save results
results_df.to_csv('outputs/metrics/threshold_sweep_tail_only_k5.csv', index=False)
print("\nSaved: outputs/metrics/threshold_sweep_tail_only_k5.csv")

# Plot
import matplotlib.pyplot as plt
fig, axes = plt.subplots(2, 2, figsize=(12, 10))

ax = axes[0, 0]
ax.plot(results_df['percentile'], results_df['f1'], 'b-', linewidth=2)
ax.axvline(best_f1_row['percentile'], color='r', linestyle='--', label=f'Best F1={best_f1_row["f1"]:.3f} at pct={best_f1_row["percentile"]}')
ax.set_xlabel('Threshold Percentile')
ax.set_ylabel('F1 Score')
ax.set_title('F1 vs Threshold Percentile')
ax.legend()
ax.grid(True, alpha=0.3)

ax = axes[0, 1]
ax.plot(results_df['percentile'], results_df['precision'], 'g-', label='Precision')
ax.plot(results_df['percentile'], results_df['recall'], 'r-', label='Recall')
ax.axvline(best_f1_row['percentile'], color='k', linestyle='--', label=f'Best F1 pct={best_f1_row["percentile"]}')
ax.set_xlabel('Threshold Percentile')
ax.set_ylabel('Score')
ax.set_title('Precision and Recall vs Threshold')
ax.legend()
ax.grid(True, alpha=0.3)

ax = axes[1, 0]
ax.plot(results_df['percentile'], results_df['roc_auc'], 'm-', linewidth=2)
ax.set_xlabel('Threshold Percentile')
ax.set_ylabel('ROC-AUC')
ax.set_title('ROC-AUC vs Threshold Percentile (threshold independent)')
ax.grid(True, alpha=0.3)

ax = axes[1, 1]
ax.plot(results_df['percentile'], results_df['pr_auc'], 'c-', linewidth=2)
ax.set_xlabel('Threshold Percentile')
ax.set_ylabel('PR-AUC')
ax.set_title('PR-AUC vs Threshold Percentile (threshold independent)')
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('outputs/figures/threshold_sweep_tail_only_k5.png', dpi=150, bbox_inches='tight')
print("Saved: outputs/figures/threshold_sweep_tail_only_k5.png")

print("\nDone.")