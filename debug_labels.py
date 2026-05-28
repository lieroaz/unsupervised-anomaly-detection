"""
Debug script to analyze anomaly labels and RUL distribution.
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

from src.config import DataConfig
from src.preprocessing import prepare_data_for_training

print("="*80)
print("ANOMALY LABEL DEBUGGING")
print("="*80)

# Load config
data_config = DataConfig()

print(f"\nRUL threshold for anomaly: {data_config.rul_threshold} cycles")

# Load raw data to check RUL distribution
print("\n1. Loading and analyzing raw data...")
from src.preprocessing import CMAPSSDataLoader

loader = CMAPSSDataLoader(data_config)

# Load train data
train_df, test_df_raw, rul_df = loader.load_data('FD001')
train_df = loader.add_rul(train_df)
train_df = loader.add_anomaly_labels(train_df)

print(f"\nTRAIN DATA:")
print(f"  Total samples: {len(train_df)}")
print(f"  Normal samples (RUL > 30): {(train_df['anomaly'] == 0).sum()} ({(train_df['anomaly'] == 0).sum()/len(train_df)*100:.1f}%)")
print(f"  Anomaly samples (RUL <= 30): {(train_df['anomaly'] == 1).sum()} ({(train_df['anomaly'] == 1).sum()/len(train_df)*100:.1f}%)")
print(f"  RUL range: {train_df['RUL'].min():.0f} - {train_df['RUL'].max():.0f}")

# Load test data
test_df = loader.add_rul(test_df_raw)
test_df = loader.add_anomaly_labels(test_df)

print(f"\nTEST DATA:")
print(f"  Total samples: {len(test_df)}")
print(f"  Normal samples (RUL > 30): {(test_df['anomaly'] == 0).sum()} ({(test_df['anomaly'] == 0).sum()/len(test_df)*100:.1f}%)")
print(f"  Anomaly samples (RUL <= 30): {(test_df['anomaly'] == 1).sum()} ({(test_df['anomaly'] == 1).sum()/len(test_df)*100:.1f}%)")
print(f"  RUL range: {test_df['RUL'].min():.0f} - {test_df['RUL'].max():.0f}")

# Check RUL distribution
print("\n2. RUL distribution analysis...")

train_rul_stats = train_df.groupby('unit_id')['RUL'].agg(['min', 'max', 'mean'])
test_rul_stats = test_df.groupby('unit_id')['RUL'].agg(['min', 'max', 'mean'])

print(f"\nTRAIN - RUL per unit:")
print(f"  Min RUL across units: {train_rul_stats['min'].min():.0f}")
print(f"  Max RUL across units: {train_rul_stats['max'].max():.0f}")
print(f"  Mean RUL: {train_df['RUL'].mean():.1f}")

print(f"\nTEST - RUL per unit:")
print(f"  Min RUL across units: {test_rul_stats['min'].min():.0f}")
print(f"  Max RUL across units: {test_rul_stats['max'].max():.0f}")
print(f"  Mean RUL: {test_df['RUL'].mean():.1f}")

# Check if test units reach failure
print("\n3. Checking if test units reach failure (RUL=1)...")
train_units_at_failure = train_df[train_df['RUL'] == 1]['unit_id'].unique()
test_units_at_failure = test_df[test_df['RUL'] == 1]['unit_id'].unique()

print(f"  Train units reaching failure: {len(train_units_at_failure)} / {train_df['unit_id'].nunique()}")
print(f"  Test units reaching failure: {len(test_units_at_failure)} / {test_df['unit_id'].nunique()}")

# Analyze windowed data
print("\n4. Analyzing windowed data...")
data = prepare_data_for_training(data_config, 'FD001', return_test=True)

print(f"\nTRAIN WINDOWS:")
print(f"  Total windows: {len(data['train_windows'])}")
print(f"  Normal windows: {(data['train_labels'] == 0).sum()} ({(data['train_labels'] == 0).sum()/len(data['train_labels'])*100:.1f}%)")
print(f"  Anomaly windows: {(data['train_labels'] == 1).sum()} ({(data['train_labels'] == 1).sum()/len(data['train_labels'])*100:.1f}%)")

print(f"\nTEST WINDOWS:")
print(f"  Total windows: {len(data['test_windows'])}")
print(f"  Normal windows: {(data['test_labels'] == 0).sum()} ({(data['test_labels'] == 0).sum()/len(data['test_labels'])*100:.1f}%)")
print(f"  Anomaly windows: {(data['test_labels'] == 1).sum()} ({(data['test_labels'] == 1).sum()/len(data['test_labels'])*100:.1f}%)")

# Check specific test units
print("\n5. Analyzing specific test units...")
test_unit_labels = pd.DataFrame({
    'unit_id': data['test_unit_ids'],
    'label': data['test_labels']
})

units_with_anomalies = test_unit_labels[test_unit_labels['label'] == 1]['unit_id'].unique()
print(f"  Test units with anomaly windows: {len(units_with_anomalies)} / {test_unit_labels['unit_id'].nunique()}")

# Sample a few units
print("\n6. Sampling individual test units...")
for unit_id in test_unit_labels['unit_id'].unique()[:5]:
    unit_mask = test_unit_labels['unit_id'] == unit_id
    unit_labels = test_unit_labels[unit_mask]['label'].values
    n_anomaly = (unit_labels == 1).sum()
    n_total = len(unit_labels)
    
    # Get RUL for this unit from raw data
    unit_df = test_df[test_df['unit_id'] == unit_id]
    min_rul = unit_df['RUL'].min()
    max_rul = unit_df['RUL'].max()
    
    print(f"  Unit {unit_id}: {n_anomaly}/{n_total} anomaly windows, RUL range: {min_rul:.0f}-{max_rul:.0f}")

# Visualize
print("\n7. Creating visualizations...")
fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# RUL histogram - train
ax = axes[0, 0]
ax.hist(train_df['RUL'], bins=50, alpha=0.7, color='blue', edgecolor='black')
ax.axvline(30, color='red', linestyle='--', linewidth=2, label='Anomaly threshold (RUL=30)')
ax.set_xlabel('RUL (cycles)')
ax.set_ylabel('Frequency')
ax.set_title('Train: RUL Distribution')
ax.legend()
ax.grid(True, alpha=0.3)

# RUL histogram - test
ax = axes[0, 1]
ax.hist(test_df['RUL'], bins=50, alpha=0.7, color='green', edgecolor='black')
ax.axvline(30, color='red', linestyle='--', linewidth=2, label='Anomaly threshold (RUL=30)')
ax.set_xlabel('RUL (cycles)')
ax.set_ylabel('Frequency')
ax.set_title('Test: RUL Distribution')
ax.legend()
ax.grid(True, alpha=0.3)

# Sample trajectories - train
ax = axes[1, 0]
for unit_id in train_df['unit_id'].unique()[:10]:
    unit_data = train_df[train_df['unit_id'] == unit_id].sort_values('cycle')
    ax.plot(unit_data['cycle'], unit_data['RUL'], alpha=0.5, linewidth=1)
ax.axhline(30, color='red', linestyle='--', linewidth=2, label='Anomaly threshold')
ax.set_xlabel('Cycle')
ax.set_ylabel('RUL')
ax.set_title('Train: Sample RUL Trajectories (10 units)')
ax.legend()
ax.grid(True, alpha=0.3)

# Sample trajectories - test
ax = axes[1, 1]
for unit_id in test_df['unit_id'].unique()[:10]:
    unit_data = test_df[test_df['unit_id'] == unit_id].sort_values('cycle')
    ax.plot(unit_data['cycle'], unit_data['RUL'], alpha=0.5, linewidth=1)
ax.axhline(30, color='red', linestyle='--', linewidth=2, label='Anomaly threshold')
ax.set_xlabel('Cycle')
ax.set_ylabel('RUL')
ax.set_title('Test: Sample RUL Trajectories (10 units)')
ax.legend()
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('outputs/figures/debug_labels.png', dpi=300, bbox_inches='tight')
print("   Saved: outputs/figures/debug_labels.png")

print("\n" + "="*80)
print("LABEL DEBUGGING COMPLETE")
print("="*80)
