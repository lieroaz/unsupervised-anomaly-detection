"""
Focused debug: compare train/test distributions and normalization.
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd

project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

from src.config import DataConfig
from src.preprocessing import prepare_data_for_training, CMAPSSDataLoader

print("="*80)
print("DISTRIBUTION COMPARISON: TRAIN vs TEST")
print("="*80)

data_config = DataConfig()

# Compare normalization
loader = CMAPSSDataLoader(data_config)
data = prepare_data_for_training(data_config, 'FD001', return_test=True)

train_df = data['train_df']
test_df = data['test_df']
feature_columns = data['feature_columns']

print(f"\nFeature columns: {len(feature_columns)}")
print(f"Train df shape: {train_df.shape}")
print(f"Test df shape: {test_df.shape}")

# Check RUL and anomaly distribution in train
print(f"\nTRAIN - RUL stats: min={train_df['RUL'].min():.0f}, max={train_df['RUL'].max():.0f}")
print(f"TRAIN - Anomaly ratio: {(train_df['anomaly'] == 1).sum()}/{len(train_df)} ({(train_df['anomaly'] == 1).sum()/len(train_df)*100:.1f}%)")

print(f"\nTEST - RUL stats: min={test_df['RUL'].min():.0f}, max={test_df['RUL'].max():.0f}")
print(f"TEST - Anomaly ratio: {(test_df['anomaly'] == 1).sum()}/{len(test_df)} ({(test_df['anomaly'] == 1).sum()/len(test_df)*100:.1f}%)")

# Compare feature statistics between train normal and test
train_normal = train_df[train_df['anomaly'] == 0]
test_normal = test_df[test_df['anomaly'] == 0]
test_anomaly = test_df[test_df['anomaly'] == 1]

print(f"\n" + "="*80)
print("FEATURE DISTRIBUTION COMPARISON (first 5 sensors)")
for col in feature_columns[:5]:
    print(f"\n{col}:")
    print(f"  Train Normal: mean={train_normal[col].mean():.4f}, std={train_normal[col].std():.4f}")
    print(f"  Test Normal:  mean={test_normal[col].mean():.4f}, std={test_normal[col].std():.4f}")
    print(f"  Test Anomaly: mean={test_anomaly[col].mean():.4f}, std={test_anomaly[col].std():.4f}")

# Check if normalization is being applied correctly
# Get the scaler and check its means/stds
print(f"\n" + "="*80)
print("SCALER ANALYSIS")
preprocessor = data['preprocessor']
print(f"Scaler type: {type(preprocessor.scaler).__name__}")
print(f"Scaler mean (first 5): {preprocessor.scaler.mean_[:5]}")
print(f"Scaler scale (first 5): {preprocessor.scaler.scale_[:5]}")

# Check if train_normal zero-centered after transform
print(f"\nTrain Normal - actual mean of normalized values:")
for col in feature_columns[:5]:
    print(f"  {col}: {train_normal[col].mean():.6f}")

print(f"\nTest values - actual mean of normalized values:")
for col in feature_columns[:5]:
    print(f"  {col}: test_normal={test_normal[col].mean():.6f}, test_anomaly={test_anomaly[col].mean():.6f}")

# Check units that have anomaly windows in test
print(f"\n" + "="*80)
print("TEST UNITS WITH ANOMALY WINDOWS")
for unit_id in test_df['unit_id'].unique():
    unit_df = test_df[test_df['unit_id'] == unit_id].sort_values('cycle')
    n_anomaly = (unit_df['anomaly'] == 1).sum()
    if n_anomaly > 0:
        print(f"Unit {int(unit_id)}: {n_anomaly}/{len(unit_df)} anomaly, RUL range {unit_df['RUL'].min():.0f}-{unit_df['RUL'].max():.0f}")

print("\n" + "="*80)
print("DEBUG COMPLETE")
print("="*80)
