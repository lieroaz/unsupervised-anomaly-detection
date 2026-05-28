"""
Diagnostic script to analyze LSTM Autoencoder reconstruction errors.
"""

import sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

from src.config import DataConfig, LSTMAutoEncoderConfig, InferenceConfig
from src.preprocessing import prepare_data_for_training
from src.datasets import split_train_val, CMAPSSWindowDataset
from src.deep_learning import load_model_for_inference, AnomalyDetector
from src.utils import get_device
from torch.utils.data import DataLoader

print("="*80)
print("LSTM Autoencoder Diagnostic Analysis")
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
from src.deep_learning import LSTMAutoEncoder
model_path = Path("models/lstm_ae_FD001_best.pth")

if not model_path.exists():
    print(f"ERROR: Model not found at {model_path}")
    print("Please train the model first: python main.py --model lstm_ae --dataset FD001 --epochs 5")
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

# Compute reconstruction errors on train set
print("\n3. Computing reconstruction errors on train set...")
train_dataset = CMAPSSWindowDataset(train_windows, train_labels, train_unit_ids)
train_loader = DataLoader(train_dataset, batch_size=64, shuffle=False)

train_errors, _ = detector.compute_reconstruction_errors(train_loader)

# Separate normal and anomaly errors
normal_mask = train_labels == 0
anomaly_mask = train_labels == 1

normal_errors = train_errors[normal_mask]
anomaly_errors = train_errors[anomaly_mask]

print("\n4. ANALYSIS OF RECONSTRUCTION ERRORS:")
print("="*80)
print(f"Total train samples: {len(train_errors)}")
print(f"Normal samples: {len(normal_errors)} ({len(normal_errors)/len(train_errors)*100:.1f}%)")
print(f"Anomaly samples: {len(anomaly_errors)} ({len(anomaly_errors)/len(train_errors)*100:.1f}%)")
print()
print(f"Normal errors:")
print(f"  Mean: {normal_errors.mean():.6f}")
print(f"  Std:  {normal_errors.std():.6f}")
print(f"  Min:  {normal_errors.min():.6f}")
print(f"  Max:  {normal_errors.max():.6f}")
print()
print(f"Anomaly errors:")
print(f"  Mean: {anomaly_errors.mean():.6f}")
print(f"  Std:  {anomaly_errors.std():.6f}")
print(f"  Min:  {anomaly_errors.min():.6f}")
print(f"  Max:  {anomaly_errors.max():.6f}")
print()

# Check if anomaly errors are higher (expected behavior)
if anomaly_errors.mean() > normal_errors.mean():
    print("[OK] CORRECT: Anomaly errors > Normal errors")
    print(f"   Ratio: {anomaly_errors.mean() / normal_errors.mean():.2f}x")
else:
    print("[ERROR] PROBLEM: Normal errors >= Anomaly errors")
    print("   This indicates the model is NOT learning to detect anomalies!")
    print(f"   Ratio: {normal_errors.mean() / anomaly_errors.mean():.2f}x (inverted)")

print()
print("="*80)

# Compute thresholds
print("\n5. THRESHOLD ANALYSIS:")
print("="*80)

# WRONG: Threshold on ALL data (current implementation)
threshold_all = np.percentile(train_errors, 95)
print(f"Threshold on ALL train data (95th percentile): {threshold_all:.6f}")

# CORRECT: Threshold on NORMAL data only
threshold_normal = np.percentile(normal_errors, 95)
print(f"Threshold on NORMAL data only (95th percentile): {threshold_normal:.6f}")

print()
print(f"Difference: {abs(threshold_all - threshold_normal):.6f}")
print()

# Predictions with WRONG threshold
pred_wrong = (train_errors > threshold_all).astype(int)
tp_wrong = np.sum((pred_wrong == 1) & (train_labels == 1))
fp_wrong = np.sum((pred_wrong == 1) & (train_labels == 0))
tn_wrong = np.sum((pred_wrong == 0) & (train_labels == 0))
fn_wrong = np.sum((pred_wrong == 0) & (train_labels == 1))

print("Predictions with WRONG threshold (on all data):")
print(f"  TP: {tp_wrong}, FP: {fp_wrong}, TN: {tn_wrong}, FN: {fn_wrong}")
print(f"  Precision: {tp_wrong/(tp_wrong+fp_wrong) if (tp_wrong+fp_wrong)>0 else 0:.3f}")
print(f"  Recall: {tp_wrong/(tp_wrong+fn_wrong) if (tp_wrong+fn_wrong)>0 else 0:.3f}")

# Predictions with CORRECT threshold
pred_correct = (train_errors > threshold_normal).astype(int)
tp_correct = np.sum((pred_correct == 1) & (train_labels == 1))
fp_correct = np.sum((pred_correct == 1) & (train_labels == 0))
tn_correct = np.sum((pred_correct == 0) & (train_labels == 0))
fn_correct = np.sum((pred_correct == 0) & (train_labels == 1))

print()
print("Predictions with CORRECT threshold (on normal data only):")
print(f"  TP: {tp_correct}, FP: {fp_correct}, TN: {tn_correct}, FN: {fn_correct}")
print(f"  Precision: {tp_correct/(tp_correct+fp_correct) if (tp_correct+fp_correct)>0 else 0:.3f}")
print(f"  Recall: {tp_correct/(tp_correct+fn_correct) if (tp_correct+fn_correct)>0 else 0:.3f}")

print()
print("="*80)

# Visualization
print("\n6. Creating visualization...")
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Histogram
ax = axes[0]
ax.hist(normal_errors, bins=50, alpha=0.6, label='Normal', color='green', edgecolor='black')
ax.hist(anomaly_errors, bins=50, alpha=0.6, label='Anomaly', color='red', edgecolor='black')
ax.axvline(threshold_all, color='orange', linestyle='--', linewidth=2, label=f'Threshold (all): {threshold_all:.4f}')
ax.axvline(threshold_normal, color='blue', linestyle='--', linewidth=2, label=f'Threshold (normal): {threshold_normal:.4f}')
ax.set_xlabel('Reconstruction Error')
ax.set_ylabel('Frequency')
ax.set_title('Distribution of Reconstruction Errors')
ax.legend()
ax.grid(True, alpha=0.3)

# Box plot
ax = axes[1]
ax.boxplot([normal_errors, anomaly_errors], labels=['Normal', 'Anomaly'])
ax.axhline(threshold_all, color='orange', linestyle='--', linewidth=2, label='Threshold (all)')
ax.axhline(threshold_normal, color='blue', linestyle='--', linewidth=2, label='Threshold (normal)')
ax.set_ylabel('Reconstruction Error')
ax.set_title('Reconstruction Error Distribution')
ax.legend()
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('outputs/figures/diagnostic_reconstruction_errors.png', dpi=300, bbox_inches='tight')
print("Saved: outputs/figures/diagnostic_reconstruction_errors.png")

# plt.show()  # Commented out to avoid blocking

print("\n" + "="*80)
print("DIAGNOSTIC COMPLETE")
print("="*80)
