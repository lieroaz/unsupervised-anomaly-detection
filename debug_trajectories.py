"""
Per-unit reconstruction error vs cycle analysis.
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

from src.config import DataConfig, LSTMAutoEncoderConfig, InferenceConfig
from src.preprocessing import prepare_data_for_training
from src.deep_learning import load_model_for_inference, AnomalyDetector, LSTMAutoEncoder
from src.utils import get_device
from src.datasets import CMAPSSWindowDataset
from torch.utils.data import DataLoader

data_config = DataConfig()
model_config = LSTMAutoEncoderConfig()
inference_config = InferenceConfig()
device = get_device('cpu')

data = prepare_data_for_training(data_config, 'FD001', return_test=True)
model_config.input_dim = len(data['feature_columns'])
seq_len = data['train_windows'].shape[1]

model = load_model_for_inference(
    LSTMAutoEncoder,
    Path("models/lstm_ae_FD001_best.pth"),
    model_config, seq_len, device
)

detector = AnomalyDetector(model, inference_config, device, 'autoencoder')

# Normal train threshold
normal_mask = data['train_labels'] == 0
normal_ds = CMAPSSWindowDataset(
    data['train_windows'][normal_mask],
    data['train_labels'][normal_mask],
    data['train_unit_ids'][normal_mask]
)
train_errors, _ = detector.compute_reconstruction_errors(
    DataLoader(normal_ds, batch_size=64, shuffle=False)
)
threshold = np.percentile(train_errors, 95)

# Test set
test_ds = CMAPSSWindowDataset(
    data['test_windows'], data['test_labels'], data['test_unit_ids']
)
test_errors, _ = detector.compute_reconstruction_errors(
    DataLoader(test_ds, batch_size=64, shuffle=False)
)

# Get RUL for each test window
test_df = data['test_df']

# Build per-unit data
test_results = pd.DataFrame({
    'unit_id': data['test_unit_ids'],
    'label': data['test_labels'],
    'error': test_errors
})

print(f"Threshold (95th train normal percentile): {threshold:.4f}")
print(f"Global stats: normal error mean={test_errors[data['test_labels']==0].mean():.4f}, "
      f"anomaly error mean={test_errors[data['test_labels']==1].mean():.4f}")

# Also check raw RUL values from RUL file
from src.preprocessing import CMAPSSDataLoader
loader = CMAPSSDataLoader(data_config)
_, _, rul_df = loader.load_data('FD001')
print(f"\nRUL file values (first 10): {rul_df['RUL'].values[:10]}")
print(f"RUL file stats: min={rul_df['RUL'].min()}, max={rul_df['RUL'].max()}, "
      f"mean={rul_df['RUL'].mean():.1f}")

# Check units with anomalies
anomaly_units = test_results[test_results['label'] == 1]['unit_id'].unique()
print(f"\nUnits with anomaly windows: {len(anomaly_units)}")
print(f"Anomaly windows per unit:")
for uid in sorted(anomaly_units)[:10]:
    ud = test_results[test_results['unit_id'] == uid]
    na = (ud['label'] == 1).sum()
    # Get RUL for anomaly windows in this unit
    unit_df = test_df[test_df['unit_id'] == uid].sort_values('cycle')
    mean_err_normal = ud[ud['label']==0]['error'].mean()
    mean_err_anom = ud[ud['label']==1]['error'].mean()
    print(f"  Unit {int(uid)}: {na} anomaly windows, "
          f"norm_err={mean_err_normal:.4f}, anom_err={mean_err_anom:.4f}, "
          f"RUL range={unit_df['RUL'].min():.0f}-{unit_df['RUL'].max():.0f}")

# Plot per-unit error vs cycle for a few units
fig, axes = plt.subplots(3, 2, figsize=(14, 10))
units_to_plot = [18, 20, 31, 34, 35, 100]

for idx, unit_id in enumerate(units_to_plot):
    row, col = idx // 2, idx % 2
    ax = axes[row, col]
    
    unit_df = test_df[test_df['unit_id'] == unit_id].sort_values('cycle').reset_index(drop=True)
    
    # Get corresponding errors (match by order in unit_df)
    unit_mask = data['test_unit_ids'] == unit_id
    unit_errors = test_errors[unit_mask]
    
    # The sliding windows start from the first window_size cycles
    # First window starts at cycle 0 (or index 0)
    # Window for index maps to cycle window_size-1 + index in window array
    window_size = data_config.window_size
    
    # Map window index to cycle
    # Window i covers cycles [i, i+window_size-1]
    # The label is at cycle i+window_size-1 = unit_df.iloc[i+window_size-1]['cycle']
    unit_cycles = unit_df['cycle'].values
    window_labels = data['test_labels'][unit_mask]
    
    # Get RUL for the last timestep of each window
    window_rul = []
    window_cycles = []
    for i in range(len(unit_df) - window_size + 1):
        window_rul.append(unit_df['RUL'].iloc[i + window_size - 1])
        window_cycles.append(unit_df['cycle'].iloc[i + window_size - 1])
    
    # Plot
    ax.plot(window_cycles, unit_errors, 'b-', label='Reconstruction Error', linewidth=1.5)
    ax.axhline(threshold, color='orange', linestyle='--', label=f'Threshold ({threshold:.3f})', linewidth=1)
    
    # Highlight anomaly regions
    anomaly_window_indices = np.where(window_labels == 1)[0]
    for idx2 in anomaly_window_indices:
        ax.axvspan(window_cycles[idx2], window_cycles[idx2], color='red', alpha=0.5)
    
    # Add RUL as second y-axis
    ax2 = ax.twinx()
    ax2.plot(window_cycles, window_rul, 'g--', alpha=0.5, linewidth=0.8, label='RUL')
    ax2.axhline(30, color='red', linestyle=':', alpha=0.5, linewidth=0.8)
    ax2.set_ylabel('RUL', color='g')
    ax2.tick_params(axis='y', labelcolor='g')
    
    ax.set_xlabel('Cycle')
    ax.set_ylabel('Reconstruction Error')
    ax.set_title(f'Unit {int(unit_id)}')
    ax.legend(loc='upper left')
    ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('outputs/figures/per_unit_errors.png', dpi=150, bbox_inches='tight')
print("\nSaved: outputs/figures/per_unit_errors.png")

# Also plot error vs RUL scatter
fig, ax = plt.subplots(figsize=(10, 6))
test_results = pd.DataFrame({
    'error': test_errors,
    'RUL': 0  # placeholder
})

# Map error to RUL (last timestep RUL)
all_rul = []
all_errors2 = []
all_labels = []
for uid in np.unique(data['test_unit_ids']):
    mask = data['test_unit_ids'] == uid
    unit_df = test_df[test_df['unit_id'] == uid].sort_values('cycle')
    unit_errors = test_errors[mask]
    unit_labels = data['test_labels'][mask]
    
    for i in range(len(unit_errors)):
        window_rul_val = unit_df['RUL'].iloc[i + window_size - 1]
        all_rul.append(window_rul_val)
        all_errors2.append(unit_errors[i])
        all_labels.append(unit_labels[i])

all_rul = np.array(all_rul)
all_errors2 = np.array(all_errors2)
all_labels = np.array(all_labels)

sc = ax.scatter(all_rul, all_errors2, c=all_labels, cmap='RdYlGn', alpha=0.3, s=5)
ax.axhline(threshold, color='orange', linestyle='--', label=f'Threshold')
ax.axvline(30, color='red', linestyle=':', label='RUL=30')
ax.set_xlabel('RUL (cycles)')
ax.set_ylabel('Reconstruction Error')
ax.set_title('Reconstruction Error vs RUL (Test Set)')
plt.colorbar(sc, label='Label (0=Normal, 1=Anomaly)')
ax.legend()
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('outputs/figures/error_vs_rul.png', dpi=150, bbox_inches='tight')
print("Saved: outputs/figures/error_vs_rul.png")

print("\nDONE")
