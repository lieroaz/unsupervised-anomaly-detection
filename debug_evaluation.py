"""
Comprehensive debugging script for LSTM Autoencoder evaluation pipeline.
"""

import sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score, roc_curve

project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

from src.config import DataConfig, LSTMAutoEncoderConfig, InferenceConfig
from src.preprocessing import prepare_data_for_training
from src.datasets import split_train_val, CMAPSSWindowDataset
from src.deep_learning import load_model_for_inference, AnomalyDetector, LSTMAutoEncoder
from src.metrics import calculate_metrics
from src.utils import get_device
from torch.utils.data import DataLoader

print("="*80)
print("COMPREHENSIVE EVALUATION DEBUGGING")
print("="*80)

# Load config
data_config = DataConfig()
model_config = LSTMAutoEncoderConfig()
inference_config = InferenceConfig()
device = get_device('cpu')

# Prepare data
print("\n1. Loading data...")
data = prepare_data_for_training(data_config, 'FD001', return_test=True)

# Split train/val
train_windows, train_labels, train_unit_ids, val_windows, val_labels, val_unit_ids = split_train_val(
    data['train_windows'],
    data['train_labels'],
    data['train_unit_ids'],
    val_split=0.2,
    random_seed=42
)

# Set correct input dimension
model_config.input_dim = len(data['feature_columns'])
seq_len = data['train_windows'].shape[1]

# Load trained model
print("\n2. Loading trained model...")
model_path = Path("models/lstm_ae_FD001_best.pth")

if not model_path.exists():
    print(f"ERROR: Model not found at {model_path}")
    sys.exit(1)

model = load_model_for_inference(
    LSTMAutoEncoder,
    model_path,
    model_config,
    seq_len,
    device
)

# Create detector
detector = AnomalyDetector(model, inference_config, device, 'autoencoder')

# ============================================================================
# STEP 1: Compute reconstruction errors on NORMAL training data only
# ============================================================================
print("\n3. Computing reconstruction errors on NORMAL training data...")
normal_mask = train_labels == 0
normal_train_windows = train_windows[normal_mask]
normal_train_labels = train_labels[normal_mask]
normal_train_unit_ids = train_unit_ids[normal_mask]

print(f"   Normal training samples: {len(normal_train_windows)} / {len(train_windows)}")

normal_train_dataset = CMAPSSWindowDataset(normal_train_windows, normal_train_labels, normal_train_unit_ids)
normal_train_loader = DataLoader(normal_train_dataset, batch_size=64, shuffle=False)

train_errors, _ = detector.compute_reconstruction_errors(normal_train_loader)

print(f"   Train errors shape: {train_errors.shape}")
print(f"   Train errors - Mean: {train_errors.mean():.6f}, Std: {train_errors.std():.6f}")
print(f"   Train errors - Min: {train_errors.min():.6f}, Max: {train_errors.max():.6f}")

# ============================================================================
# STEP 2: Fit threshold on NORMAL training data
# ============================================================================
print("\n4. Fitting threshold on NORMAL training data...")
threshold = detector.fit_threshold(train_errors, strategy='percentile', percentile=95)
print(f"   Threshold (95th percentile): {threshold:.6f}")

# ============================================================================
# STEP 3: Compute reconstruction errors on TEST data
# ============================================================================
print("\n5. Computing reconstruction errors on TEST data...")
test_dataset = CMAPSSWindowDataset(data['test_windows'], data['test_labels'], data['test_unit_ids'])
test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False)

test_errors, _ = detector.compute_reconstruction_errors(test_loader)

print(f"   Test errors shape: {test_errors.shape}")
print(f"   Test labels shape: {data['test_labels'].shape}")
print(f"   Test errors - Mean: {test_errors.mean():.6f}, Std: {test_errors.std():.6f}")
print(f"   Test errors - Min: {test_errors.min():.6f}, Max: {test_errors.max():.6f}")

# Separate by label
test_normal_mask = data['test_labels'] == 0
test_anomaly_mask = data['test_labels'] == 1

test_normal_errors = test_errors[test_normal_mask]
test_anomaly_errors = test_errors[test_anomaly_mask]

print(f"\n   Test NORMAL samples: {len(test_normal_errors)} ({len(test_normal_errors)/len(test_errors)*100:.1f}%)")
print(f"   Test NORMAL errors - Mean: {test_normal_errors.mean():.6f}, Std: {test_normal_errors.std():.6f}")

print(f"\n   Test ANOMALY samples: {len(test_anomaly_errors)} ({len(test_anomaly_errors)/len(test_errors)*100:.1f}%)")
print(f"   Test ANOMALY errors - Mean: {test_anomaly_errors.mean():.6f}, Std: {test_anomaly_errors.std():.6f}")

if test_anomaly_errors.mean() > test_normal_errors.mean():
    print(f"\n   [OK] Test anomaly errors > normal errors (ratio: {test_anomaly_errors.mean()/test_normal_errors.mean():.2f}x)")
else:
    print(f"\n   [WARNING] Test normal errors >= anomaly errors!")

# ============================================================================
# STEP 4: Test ROC-AUC with different score directions
# ============================================================================
print("\n6. Testing ROC-AUC computation...")

# Standard direction (higher error = more anomalous)
roc_auc_standard = roc_auc_score(data['test_labels'], test_errors)
print(f"   ROC-AUC (standard, errors as scores): {roc_auc_standard:.4f}")

# Inverted direction (lower error = more anomalous) - WRONG but testing
roc_auc_inverted = roc_auc_score(data['test_labels'], -test_errors)
print(f"   ROC-AUC (inverted, -errors as scores): {roc_auc_inverted:.4f}")

if roc_auc_standard > 0.6:
    print(f"\n   [OK] Standard direction gives good ROC-AUC")
elif roc_auc_inverted > 0.6:
    print(f"\n   [ERROR] Inverted direction gives better ROC-AUC - SIGN BUG!")
else:
    print(f"\n   [WARNING] Both directions give poor ROC-AUC - deeper issue")

# ============================================================================
# STEP 5: Analyze predictions with threshold
# ============================================================================
print("\n7. Analyzing predictions with threshold...")

predictions = (test_errors > threshold).astype(int)

tp = np.sum((predictions == 1) & (data['test_labels'] == 1))
fp = np.sum((predictions == 1) & (data['test_labels'] == 0))
tn = np.sum((predictions == 0) & (data['test_labels'] == 0))
fn = np.sum((predictions == 0) & (data['test_labels'] == 1))

print(f"   TP: {tp}, FP: {fp}, TN: {tn}, FN: {fn}")
print(f"   Precision: {tp/(tp+fp) if (tp+fp)>0 else 0:.4f}")
print(f"   Recall: {tp/(tp+fn) if (tp+fn)>0 else 0:.4f}")
print(f"   F1: {2*tp/(2*tp+fp+fn) if (2*tp+fp+fn)>0 else 0:.4f}")

# ============================================================================
# STEP 6: Calculate metrics using the metrics module
# ============================================================================
print("\n8. Using metrics module...")
metrics = calculate_metrics(data['test_labels'], predictions, test_errors)

print(f"   Precision: {metrics['precision']:.4f}")
print(f"   Recall: {metrics['recall']:.4f}")
print(f"   F1: {metrics['f1']:.4f}")
print(f"   ROC-AUC: {metrics['roc_auc']:.4f}")

# ============================================================================
# STEP 7: Percentile analysis
# ============================================================================
print("\n9. Percentile analysis...")
print(f"   Normal errors percentiles:")
for p in [50, 75, 90, 95, 99]:
    print(f"      {p}th: {np.percentile(test_normal_errors, p):.6f}")

print(f"\n   Anomaly errors percentiles:")
for p in [50, 75, 90, 95, 99]:
    print(f"      {p}th: {np.percentile(test_anomaly_errors, p):.6f}")

print(f"\n   Threshold: {threshold:.6f}")
print(f"   % of normal errors > threshold: {np.mean(test_normal_errors > threshold)*100:.2f}%")
print(f"   % of anomaly errors > threshold: {np.mean(test_anomaly_errors > threshold)*100:.2f}%")

# ============================================================================
# STEP 8: Visualize ROC curve
# ============================================================================
print("\n10. Creating visualizations...")

fig, axes = plt.subplots(2, 2, figsize=(14, 12))

# ROC Curve
ax = axes[0, 0]
fpr, tpr, thresholds_roc = roc_curve(data['test_labels'], test_errors)
ax.plot(fpr, tpr, linewidth=2, label=f'ROC (AUC={roc_auc_standard:.3f})')
ax.plot([0, 1], [0, 1], 'k--', linewidth=1, label='Random')
ax.set_xlabel('False Positive Rate')
ax.set_ylabel('True Positive Rate')
ax.set_title('ROC Curve')
ax.legend()
ax.grid(True, alpha=0.3)

# Histogram
ax = axes[0, 1]
ax.hist(test_normal_errors, bins=50, alpha=0.6, label='Normal', color='green', edgecolor='black')
ax.hist(test_anomaly_errors, bins=50, alpha=0.6, label='Anomaly', color='red', edgecolor='black')
ax.axvline(threshold, color='blue', linestyle='--', linewidth=2, label=f'Threshold: {threshold:.4f}')
ax.set_xlabel('Reconstruction Error')
ax.set_ylabel('Frequency')
ax.set_title('Test Set: Reconstruction Error Distribution')
ax.legend()
ax.grid(True, alpha=0.3)

# Box plot
ax = axes[1, 0]
ax.boxplot([test_normal_errors, test_anomaly_errors], tick_labels=['Normal', 'Anomaly'])
ax.axhline(threshold, color='blue', linestyle='--', linewidth=2, label='Threshold')
ax.set_ylabel('Reconstruction Error')
ax.set_title('Test Set: Error Distribution')
ax.legend()
ax.grid(True, alpha=0.3)

# Scatter plot of errors
ax = axes[1, 1]
normal_indices = np.where(test_normal_mask)[0]
anomaly_indices = np.where(test_anomaly_mask)[0]
ax.scatter(normal_indices, test_normal_errors, s=1, alpha=0.5, label='Normal', color='green')
ax.scatter(anomaly_indices, test_anomaly_errors, s=1, alpha=0.5, label='Anomaly', color='red')
ax.axhline(threshold, color='blue', linestyle='--', linewidth=2, label='Threshold')
ax.set_xlabel('Sample Index')
ax.set_ylabel('Reconstruction Error')
ax.set_title('Test Set: Reconstruction Errors Over Samples')
ax.legend()
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('outputs/figures/debug_evaluation.png', dpi=300, bbox_inches='tight')
print("   Saved: outputs/figures/debug_evaluation.png")

print("\n" + "="*80)
print("DEBUGGING COMPLETE")
print("="*80)
