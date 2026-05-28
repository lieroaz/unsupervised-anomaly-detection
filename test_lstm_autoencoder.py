"""
Test script for LSTM Autoencoder (quick test with 3 epochs).
"""

import sys
from pathlib import Path
import torch

# Add project root to path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

from src.config import DataConfig, LSTMAutoEncoderConfig, InferenceConfig
from src.preprocessing import prepare_data_for_training
from src.datasets import split_train_val, create_dataloaders
from src.deep_learning import create_lstm_autoencoder, Trainer, AnomalyDetector
from src.metrics import calculate_metrics, print_metrics_report
from src.utils import set_seed, get_device

print("="*60)
print("Testing LSTM Autoencoder Pipeline")
print("="*60)

# Set seed for reproducibility
set_seed(42)

# Get device
device = get_device('cpu')  # Force CPU for testing
print(f"\nDevice: {device}")

# Initialize configs
data_config = DataConfig()
model_config = LSTMAutoEncoderConfig()
inference_config = InferenceConfig()

# Override for quick test
model_config.num_epochs = 3
model_config.batch_size = 32
model_config.hidden_size = 64
model_config.latent_dim = 16

print(f"\nQuick test settings:")
print(f"  Epochs: {model_config.num_epochs}")
print(f"  Batch size: {model_config.batch_size}")
print(f"  Hidden size: {model_config.hidden_size}")

# Prepare data
print("\n1. Preparing data...")
data = prepare_data_for_training(data_config, 'FD001', return_test=True)

# Set correct input dimension after loading data
model_config.input_dim = len(data['feature_columns'])

print(f"Train windows: {data['train_windows'].shape}")
print(f"Test windows: {data['test_windows'].shape}")

# Split train/val
print("\n2. Splitting train/validation...")
train_windows, train_labels, train_unit_ids, val_windows, val_labels, val_unit_ids = split_train_val(
    data['train_windows'],
    data['train_labels'],
    data['train_unit_ids'],
    val_split=0.2,
    random_seed=42
)

# Create dataloaders
print("\n3. Creating dataloaders...")
train_loader, val_loader = create_dataloaders(
    train_windows,
    train_labels,
    train_unit_ids,
    val_windows,
    val_labels,
    val_unit_ids,
    batch_size=model_config.batch_size,
    normal_only=True,
    num_workers=0,
    shuffle=True
)

# Create model
print("\n4. Creating LSTM Autoencoder...")
seq_len = data['train_windows'].shape[1]
model = create_lstm_autoencoder(model_config, seq_len, device)

print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")

# Create trainer
print("\n5. Training model...")
trainer = Trainer(model, model_config, device, model_type='autoencoder')

# Train
history = trainer.train(
    train_loader,
    val_loader,
    num_epochs=model_config.num_epochs,
    model_name='test_lstm_ae'
)

print(f"\nTraining history:")
print(f"  Final train loss: {history['train_loss'][-1]:.4f}")
print(f"  Final val loss: {history['val_loss'][-1]:.4f}")

# Create anomaly detector
print("\n6. Testing inference...")
detector = AnomalyDetector(model, inference_config, device, 'autoencoder')

# Compute training errors and fit threshold
train_errors, _ = detector.compute_reconstruction_errors(train_loader)
detector.fit_threshold(train_errors, strategy='percentile', percentile=95)

# Evaluate on test set
from torch.utils.data import DataLoader
from src.datasets import CMAPSSWindowDataset

test_dataset = CMAPSSWindowDataset(data['test_windows'], data['test_labels'], data['test_unit_ids'])
test_loader = DataLoader(test_dataset, batch_size=model_config.batch_size, shuffle=False)

result = detector.predict_with_scores(test_loader)

# Calculate metrics
print("\n7. Evaluating...")
metrics = calculate_metrics(
    data['test_labels'],
    result['predictions'],
    result['scores']
)

print_metrics_report(metrics, "LSTM Autoencoder Results (Quick Test)")

print("\n" + "="*60)
print("LSTM Autoencoder test PASSED!")
print("="*60)
print("\nNote: This was a quick test with only 3 epochs.")
print("For real training, use: python main.py --model lstm_ae --dataset FD001 --epochs 50")
