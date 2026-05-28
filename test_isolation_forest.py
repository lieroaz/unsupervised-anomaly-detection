"""
Test script for classical ML model (Isolation Forest).
"""

import sys
from pathlib import Path
import numpy as np

# Add project root to path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

from src.config import DataConfig, ClassicalModelConfig
from src.preprocessing import CMAPSSDataLoader, DataPreprocessor
from src.classical import IsolationForestDetector
from src.metrics import calculate_metrics, print_metrics_report

print("="*60)
print("Testing Isolation Forest Pipeline")
print("="*60)

# Initialize
data_config = DataConfig()
classical_config = ClassicalModelConfig()
loader = CMAPSSDataLoader(data_config)
preprocessor = DataPreprocessor(data_config)

# Load data
print("\n1. Loading data...")
train_df, test_df, rul_df = loader.load_data('FD001')
train_df = loader.add_rul(train_df)
train_df = loader.add_anomaly_labels(train_df)

# Remove constant features
train_df, constant_cols = loader.remove_constant_features(train_df)
test_df = test_df.drop(columns=constant_cols)
feature_columns = [col for col in loader.get_feature_columns() if col not in constant_cols]

print(f"Features: {len(feature_columns)}")

# Prepare test data
print("\n2. Preparing test data...")
max_test_cycles = test_df.groupby('unit_id')['cycle'].max().reset_index()
max_test_cycles.columns = ['unit_id', 'max_cycle']
max_test_cycles['RUL_at_end'] = rul_df['RUL'].values

test_df = test_df.merge(max_test_cycles, on='unit_id', how='left')
test_df['RUL'] = test_df['max_cycle'] - test_df['cycle'] + test_df['RUL_at_end']
test_df.drop(['max_cycle', 'RUL_at_end'], axis=1, inplace=True)
test_df['RUL'] = test_df['RUL'].clip(upper=data_config.max_rul)
test_df = loader.add_anomaly_labels(test_df)

# Normalize
print("\n3. Normalizing features...")
preprocessor.fit_scaler(train_df, feature_columns)
train_df = preprocessor.transform(train_df)
test_df = preprocessor.transform(test_df)

# Create aggregated features
print("\n4. Creating aggregated features...")
train_features, train_labels = preprocessor.create_aggregated_features(
    train_df, feature_columns, agg_functions=['mean', 'std', 'min', 'max']
)
test_features, test_labels = preprocessor.create_aggregated_features(
    test_df, feature_columns, agg_functions=['mean', 'std', 'min', 'max']
)

print(f"Train features shape: {train_features.shape}")
print(f"Test features shape: {test_features.shape}")

# Filter only normal samples for training
print("\n5. Filtering normal samples for training...")
normal_mask = train_labels == 0
train_features_normal = train_features[normal_mask]
print(f"Normal training samples: {len(train_features_normal)}")

# Train Isolation Forest
print("\n6. Training Isolation Forest...")
model = IsolationForestDetector(classical_config)
model.fit(train_features_normal)

# Predict on test set
print("\n7. Predicting on test set...")
test_predictions = model.predict(test_features)
test_scores = model.score_samples(test_features)

# Evaluate
print("\n8. Evaluating...")
metrics = calculate_metrics(test_labels, test_predictions, test_scores)
print_metrics_report(metrics, "Isolation Forest Results")

print("\n" + "="*60)
print("Isolation Forest test PASSED!")
print("="*60)
