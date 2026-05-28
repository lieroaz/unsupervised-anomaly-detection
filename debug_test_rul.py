"""
Simple debug script to check test data RUL calculation.
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd

project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

from src.config import DataConfig
from src.preprocessing import prepare_data_for_training

print("="*80)
print("TEST DATA RUL CALCULATION DEBUG")
print("="*80)

# Load config
data_config = DataConfig()

# Load prepared data
print("\n1. Loading prepared data...")
data = prepare_data_for_training(data_config, 'FD001', return_test=True)

print(f"\nTest windows: {len(data['test_windows'])}")
print(f"Test labels: {len(data['test_labels'])}")
print(f"Anomaly windows: {(data['test_labels'] == 1).sum()} ({(data['test_labels'] == 1).sum()/len(data['test_labels'])*100:.1f}%)")

# Check test_df
test_df = data['test_df']

print(f"\n2. Test dataframe analysis:")
print(f"Total rows: {len(test_df)}")
print(f"Anomaly rows (RUL <= 30): {(test_df['anomaly'] == 1).sum()} ({(test_df['anomaly'] == 1).sum()/len(test_df)*100:.1f}%)")

# Check specific units
print(f"\n3. Checking specific test units:")

for unit_id in [1, 2, 3, 4, 5]:
    unit_df = test_df[test_df['unit_id'] == unit_id].sort_values('cycle')
    
    print(f"\nUnit {unit_id}:")
    print(f"  Cycles: {len(unit_df)}")
    print(f"  RUL range: {unit_df['RUL'].min():.1f} - {unit_df['RUL'].max():.1f}")
    print(f"  Anomaly samples: {(unit_df['anomaly'] == 1).sum()}/{len(unit_df)}")
    
    # Show last few rows
    print(f"  Last 5 cycles:")
    print(unit_df[['cycle', 'RUL', 'anomaly']].tail(5).to_string(index=False))
    
    # Check windows for this unit
    unit_mask = data['test_unit_ids'] == unit_id
    unit_windows = data['test_windows'][unit_mask]
    unit_labels = data['test_labels'][unit_mask]
    
    print(f"  Windows: {len(unit_windows)}")
    print(f"  Anomaly windows: {(unit_labels == 1).sum()}")

print("\n" + "="*80)
print("DEBUG COMPLETE")
print("="*80)
