# Anomaly Detection in Multivariate Time Series for Predictive Maintenance

A comprehensive research project implementing unsupervised anomaly detection methods for predictive maintenance using the NASA CMAPSS (Commercial Modular Aero-Propulsion System Simulation) dataset.

## Project Overview

This project implements and compares multiple anomaly detection approaches for detecting equipment degradation and predicting failures in turbofan engines:

- **Classical ML Methods**: Isolation Forest, One-Class SVM, Local Outlier Factor
- **Deep Learning Methods**: LSTM Autoencoder, LSTM Variational Autoencoder

The system is trained only on normal operational data and learns to detect anomalies by identifying deviations from normal behavior patterns.

## Features

- Production-quality modular architecture
- Comprehensive data preprocessing pipeline
- Multiple anomaly detection algorithms
- Extensive evaluation metrics including early detection capability
- Rich visualization suite
- Reproducible experiments with seed control
- GPU acceleration support
- Configurable hyperparameters
- Checkpoint saving and model persistence

## Project Structure

```
project/
│
├── data/                           # NASA CMAPSS dataset files
│   ├── train_FD001.txt
│   ├── test_FD001.txt
│   ├── RUL_FD001.txt
│   └── ... (FD002-FD004)
│
├── src/                            # Source code
│   ├── config.py                   # Configuration management
│   ├── utils.py                    # Utility functions
│   ├── preprocessing.py            # Data loading and preprocessing
│   ├── datasets.py                 # PyTorch dataset classes
│   ├── metrics.py                  # Evaluation metrics
│   ├── visualization.py            # Plotting functions
│   │
│   ├── classical/                  # Classical ML models
│   │   ├── isolation_forest.py
│   │   ├── ocsvm.py
│   │   └── lof.py
│   │
│   └── deep_learning/              # Deep learning models
│       ├── lstm_autoencoder.py
│       ├── lstm_vae.py
│       ├── trainer.py
│       └── inference.py
│
├── notebooks/                      # Jupyter notebooks
│   ├── 01_eda.ipynb               # Exploratory data analysis
│   ├── 02_preprocessing.ipynb     # Data preprocessing
│   ├── 03_baselines.ipynb         # Classical models
│   ├── 04_lstm_autoencoder.ipynb  # LSTM-AE experiments
│   ├── 05_lstm_vae.ipynb          # LSTM-VAE experiments
│   └── 06_evaluation.ipynb        # Model comparison
│
├── models/                         # Saved models
├── outputs/                        # Results and visualizations
│   ├── figures/
│   ├── metrics/
│   ├── predictions/
│   └── latent_space/
│
├── main.py                         # CLI entry point
├── requirements.txt                # Python dependencies
└── README.md                       # This file
```

## Installation

### Prerequisites

- Python 3.11 or higher
- CUDA-capable GPU (optional, for faster training)

### Setup

1. Clone or download this repository

2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Verify the data files are in the `data/` directory

## Usage

### Command Line Interface

Train models using the main.py script:

```bash
# Train Isolation Forest on FD001
python main.py --model isolation_forest --dataset FD001

# Train LSTM Autoencoder on FD001
python main.py --model lstm_ae --dataset FD001 --epochs 50

# Train LSTM VAE on FD002 with custom batch size
python main.py --model lstm_vae --dataset FD002 --epochs 100 --batch_size 128

# Train One-Class SVM on FD003
python main.py --model ocsvm --dataset FD003

# Train LOF on FD004
python main.py --model lof --dataset FD004
```

#### Available Arguments

- `--dataset`: Dataset to use (FD001, FD002, FD003, FD004)
- `--model`: Model to train (isolation_forest, ocsvm, lof, lstm_ae, lstm_vae)
- `--seed`: Random seed for reproducibility (default: 42)
- `--device`: Device to use (auto, cuda, cpu)
- `--epochs`: Number of training epochs (deep learning models only)
- `--batch_size`: Batch size (deep learning models only)

### Jupyter Notebooks

For interactive exploration and experimentation, use the provided notebooks:

```bash
jupyter notebook
```

Navigate to the `notebooks/` directory and open:

1. **01_eda.ipynb**: Explore the dataset, visualize sensor patterns, analyze correlations
2. **02_preprocessing.ipynb**: Understand data preprocessing steps
3. **03_baselines.ipynb**: Train and evaluate classical ML models
4. **04_lstm_autoencoder.ipynb**: Train and analyze LSTM Autoencoder
5. **05_lstm_vae.ipynb**: Train and analyze LSTM VAE
6. **06_evaluation.ipynb**: Compare all models and generate final results

## Dataset

The NASA CMAPSS dataset simulates turbofan engine degradation under various operational conditions:

- **FD001**: Single operating condition, single fault mode
- **FD002**: Six operating conditions, single fault mode
- **FD003**: Single operating condition, two fault modes
- **FD004**: Six operating conditions, two fault modes

Each dataset contains:
- **Training data**: Run-to-failure time series from multiple engines
- **Test data**: Time series ending before failure
- **RUL data**: Remaining Useful Life values for test engines

### Features

- 21 sensor measurements
- 3 operational settings
- Time series of varying lengths
- Multiple engine units

## Methodology

### Data Preprocessing

1. **RUL Calculation**: Compute Remaining Useful Life for each cycle
2. **Anomaly Labeling**: Mark samples within threshold (default: 30 cycles) of failure as anomalies
3. **Feature Selection**: Remove constant or low-variance features
4. **Normalization**: StandardScaler fitted only on normal training data
5. **Windowing**: Create sliding windows (default: 30 timesteps) for temporal context

### Classical Models

Classical models use aggregated statistical features from sliding windows:
- Mean, standard deviation, min, max, median
- Skewness, kurtosis (optional)

**Isolation Forest**: Isolates anomalies using random decision trees

**One-Class SVM**: Learns a decision boundary around normal data

**Local Outlier Factor**: Detects anomalies based on local density

### Deep Learning Models

**LSTM Autoencoder**:
- Encoder: LSTM layers compress sequences to latent representation
- Decoder: LSTM layers reconstruct original sequences
- Anomaly score: Reconstruction error (MSE)

**LSTM Variational Autoencoder**:
- Probabilistic latent space with mean and variance
- Reparameterization trick for backpropagation
- Loss: Reconstruction loss + β × KL divergence
- Beta annealing for stable training

### Anomaly Detection

1. Train model on normal data only
2. Compute reconstruction errors on test data
3. Set threshold using percentile of training errors (default: 95th)
4. Apply smoothing and filtering to reduce false positives
5. Classify samples exceeding threshold as anomalies

## Evaluation Metrics

### Classification Metrics
- Precision, Recall, F1-Score
- Accuracy, Specificity
- ROC-AUC, PR-AUC
- Confusion Matrix

### Early Detection Metric
- Mean/median cycles before failure when anomaly is first detected
- Detection rate (percentage of failures detected early)

## Configuration

All hyperparameters are managed through `src/config.py`:

- Data preprocessing parameters
- Model architectures
- Training settings
- Inference thresholds
- Visualization options

Modify the configuration file or override parameters via command line arguments.

## Results

Results are automatically saved to:
- `outputs/metrics/`: CSV files with evaluation metrics
- `outputs/figures/`: Visualization plots
- `outputs/predictions/`: Detailed predictions per sample
- `models/`: Trained model checkpoints

## Key Components

### Data Loading
```python
from src.preprocessing import prepare_data_for_training
from src.config import DataConfig

config = DataConfig()
data = prepare_data_for_training(config, dataset_name='FD001')
```

### Training LSTM Autoencoder
```python
from src.deep_learning import create_lstm_autoencoder, Trainer
from src.config import LSTMAutoEncoderConfig

config = LSTMAutoEncoderConfig()
model = create_lstm_autoencoder(config, seq_len=30, device=device)
trainer = Trainer(model, config, device, model_type='autoencoder')
history = trainer.train(train_loader, val_loader)
```

### Anomaly Detection
```python
from src.deep_learning import AnomalyDetector

detector = AnomalyDetector(model, inference_config, device)
detector.fit_threshold(train_errors, strategy='percentile', percentile=95)
predictions = detector.predict(test_errors)
```

## Reproducibility

All experiments use fixed random seeds for reproducibility:
- Python random
- NumPy random
- PyTorch random (CPU and GPU)

Set seed via command line: `--seed 42`

## Performance Tips

- Use GPU for deep learning models: `--device cuda`
- Adjust batch size based on available memory
- Use early stopping to prevent overfitting
- Experiment with different window sizes and thresholds

## Troubleshooting

**Out of Memory Error**: Reduce batch size or window size

**Poor Performance**: 
- Check data normalization (should use only normal training data)
- Adjust anomaly threshold
- Increase model capacity or training epochs

**Slow Training**: 
- Enable GPU acceleration
- Reduce number of LSTM layers or hidden size
- Use smaller validation set

## Future Enhancements

Potential extensions:
- Transformer-based anomaly detection
- Attention mechanism visualization
- Online learning and streaming inference
- Multi-task learning (RUL prediction + anomaly detection)
- Ensemble methods

## References

- NASA CMAPSS Dataset: [PHM Society Data Challenge](https://ti.arc.nasa.gov/tech/dash/groups/pcoe/prognostic-data-repository/)
- Malhotra et al. (2016): "LSTM-based Encoder-Decoder for Multi-sensor Anomaly Detection"
- Kingma & Welling (2014): "Auto-Encoding Variational Bayes"

## License

This project is for educational and research purposes.

## Author

Bachelor's Thesis Project - Anomaly Detection for Predictive Maintenance

## Acknowledgments

- NASA for providing the CMAPSS dataset
- PyTorch team for the deep learning framework
- Scikit-learn for classical ML implementations
