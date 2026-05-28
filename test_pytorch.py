"""
Test PyTorch installation.
"""

import torch

print("="*60)
print("PyTorch Installation Check")
print("="*60)

print(f"\nPyTorch version: {torch.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")

if torch.cuda.is_available():
    print(f"CUDA version: {torch.version.cuda}")
    print(f"GPU device: {torch.cuda.get_device_name(0)}")
    device = "cuda"
else:
    device = "cpu"

print(f"\nDevice to use: {device}")

# Test tensor creation
x = torch.randn(3, 3)
print(f"\nTest tensor created: {x.shape}")

print("\n" + "="*60)
print("PyTorch is ready!")
print("="*60)
