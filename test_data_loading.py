"""
Test script to verify the pipeline works.
"""

import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

from src.config import DataConfig
from src.preprocessing import CMAPSSDataLoader

print("="*60)
print("Testing Data Loading Pipeline")
print("="*60)

# Initialize
config = DataConfig()
loader = CMAPSSDataLoader(config)

# Load data
print("\nLoading FD001 dataset...")
train_df, test_df, rul_df = loader.load_data('FD001')

print(f"\nTrain shape: {train_df.shape}")
print(f"Test shape: {test_df.shape}")
print(f"RUL shape: {rul_df.shape}")

print(f"\nTrain engines: {train_df['unit_id'].nunique()}")
print(f"Test engines: {test_df['unit_id'].nunique()}")

# Add RUL
print("\nAdding RUL to training data...")
train_df = loader.add_rul(train_df)
print(f"RUL column added. Range: {train_df['RUL'].min()} - {train_df['RUL'].max()}")

# Add anomaly labels
print("\nAdding anomaly labels...")
train_df = loader.add_anomaly_labels(train_df)
anomaly_count = train_df['anomaly'].sum()
total_count = len(train_df)
print(f"Anomalies: {anomaly_count} / {total_count} ({anomaly_count/total_count*100:.2f}%)")

# Check for constant features
print("\nChecking for constant features...")
feature_cols = config.setting_cols + config.sensor_cols
std_values = train_df[feature_cols].std()
constant_features = std_values[std_values == 0].index.tolist()
print(f"Constant features: {len(constant_features)}")
print(f"Useful features: {len(feature_cols) - len(constant_features)}")

print("\n" + "="*60)
print("Data loading test PASSED!")
print("="*60)
