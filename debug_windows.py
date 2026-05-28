"""
Debug sliding window creation for test data.
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd

project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

from src.config import DataConfig
from src.preprocessing import CMAPSSDataLoader, DataPreprocessor

print("="*80)
print("SLIDING WINDOW CREATION DEBUGGING")
print("="*80)

# Load config
data_config = DataConfig()

print(f"\nWindow size: {data_config.window_size}")
print(f"Stride: {data_config.stride}")
print(f"RUL threshold: {data_config.rul_threshold}")

# Load raw data
loader = CMAPSSDataLoader(data_config)
train_df, test_df_raw, rul_df = loader.load_data('FD001')
test_df = loader.add_rul(test_df_raw)
test_df = loader.add_anomaly_labels(test_df)

# Initialize preprocessor
preprocessor = DataPreprocessor(data_config)

# Get feature columns
feature_columns = data_config.setting_cols + data_config.sensor_cols

# Analyze a specific unit in detail
print("\n" + "="*80)
print("DETAILED ANALYSIS OF UNIT 1")
print("="*80)

unit_id = 1
unit_df = test_df[test_df['unit_id'] == unit_id].sort_values('cycle')

print(f"\nUnit {unit_id} raw data:")
print(f"  Total cycles: {len(unit_df)}")
print(f"  RUL range: {unit_df['RUL'].min():.0f} - {unit_df['RUL'].max():.0f}")
print(f"  Anomaly samples (RUL <= 30): {(unit_df['anomaly'] == 1).sum()}")
print(f"  Normal samples (RUL > 30): {(unit_df['anomaly'] == 0).sum()}")

print(f"\nLast 10 cycles of Unit {unit_id}:")
print(unit_df[['cycle', 'RUL', 'anomaly']].tail(10).to_string(index=False))

# Manually create windows for this unit
print(f"\n" + "="*80)
print(f"MANUAL WINDOW CREATION FOR UNIT {unit_id}")
print("="*80)

window_size = data_config.window_size
stride = data_config.stride

features = unit_df[feature_columns].values
labels = unit_df['anomaly'].values
rul_values = unit_df['RUL'].values

print(f"\nFeatures shape: {features.shape}")
print(f"Labels shape: {labels.shape}")

windows = []
window_labels = []
window_rul = []

for i in range(0, len(features) - window_size + 1, stride):
    window = features[i:i + window_size]
    # Label is the label of the LAST timestep in the window
    label = labels[i + window_size - 1]
    rul = rul_values[i + window_size - 1]
    
    windows.append(window)
    window_labels.append(label)
    window_rul.append(rul)
    
    if i < 3 or i >= len(features) - window_size - 2:  # Print first 3 and last 3
        print(f"\nWindow {len(windows)-1}:")
        print(f"  Indices: {i} to {i + window_size - 1}")
        print(f"  Last timestep RUL: {rul:.0f}")
        print(f"  Last timestep label: {label}")

print(f"\nTotal windows created: {len(windows)}")
print(f"Anomaly windows: {sum(window_labels)} ({sum(window_labels)/len(window_labels)*100:.1f}%)")
print(f"Normal windows: {len(window_labels) - sum(window_labels)} ({(len(window_labels) - sum(window_labels))/len(window_labels)*100:.1f}%)")

# Now check what the preprocessor creates
print(f"\n" + "="*80)
print("PREPROCESSOR WINDOW CREATION")
print("="*80)

# Normalize test data
test_df_normalized = preprocessor.normalize_features(test_df, feature_columns, fit=False)

# Create windows
test_windows, test_labels, test_unit_ids = preprocessor.create_sliding_windows(
    test_df_normalized,
    feature_columns
)

# Filter for unit 1
unit_1_mask = test_unit_ids == unit_id
unit_1_windows = test_windows[unit_1_mask]
unit_1_labels = test_labels[unit_1_mask]

print(f"\nPreprocessor created for Unit {unit_id}:")
print(f"  Total windows: {len(unit_1_windows)}")
print(f"  Anomaly windows: {(unit_1_labels == 1).sum()}")
print(f"  Normal windows: {(unit_1_labels == 0).sum()}")

# Check multiple units
print(f"\n" + "="*80)
print("ANALYSIS OF MULTIPLE TEST UNITS")
print("="*80)

for unit_id in [1, 2, 3, 4, 5, 10, 20, 50]:
    unit_df = test_df[test_df['unit_id'] == unit_id].sort_values('cycle')
    
    # Raw data stats
    n_cycles = len(unit_df)
    min_rul = unit_df['RUL'].min()
    max_rul = unit_df['RUL'].max()
    n_anomaly_raw = (unit_df['anomaly'] == 1).sum()
    
    # Window stats
    unit_mask = test_unit_ids == unit_id
    n_windows = unit_mask.sum()
    n_anomaly_windows = (test_labels[unit_mask] == 1).sum()
    
    # Expected windows
    expected_windows = (n_cycles - window_size) // stride + 1
    
    print(f"\nUnit {unit_id}:")
    print(f"  Cycles: {n_cycles}, RUL: {min_rul:.0f}-{max_rul:.0f}")
    print(f"  Raw anomaly samples: {n_anomaly_raw}/{n_cycles} ({n_anomaly_raw/n_cycles*100:.1f}%)")
    print(f"  Windows: {n_windows} (expected: {expected_windows})")
    print(f"  Anomaly windows: {n_anomaly_windows}/{n_windows} ({n_anomaly_windows/n_windows*100:.1f}% if n_windows > 0 else 0)")
    
    if n_anomaly_raw > 0 and n_anomaly_windows == 0:
        print(f"  [WARNING] Unit has anomalies but no anomaly windows!")

print("\n" + "="*80)
print("DEBUGGING COMPLETE")
print("="*80)
