"""
Data loading and preprocessing utilities for NASA CMAPSS dataset.
"""

import numpy as np
import pandas as pd
from pathlib import Path
from typing import Tuple, Optional, List, Dict
import warnings
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler
from scipy.stats import kurtosis, skew
import pickle

from .config import DataConfig, DATA_DIR


class CMAPSSDataLoader:
    """
    Loader for NASA CMAPSS (Commercial Modular Aero-Propulsion System Simulation) dataset.
    """
    
    def __init__(self, config: DataConfig):
        """
        Initialize data loader.
        
        Args:
            config: Data configuration
        """
        self.config = config
        self.data_dir = DATA_DIR
        
    def load_data(
        self,
        dataset_name: Optional[str] = None
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """
        Load train, test, and RUL data for specified dataset.
        
        Args:
            dataset_name: Dataset name (FD001, FD002, FD003, FD004)
            
        Returns:
            Tuple of (train_df, test_df, rul_df)
        """
        if dataset_name is None:
            dataset_name = self.config.dataset_name
        
        # File paths
        train_file = self.data_dir / f"train_{dataset_name}.txt"
        test_file = self.data_dir / f"test_{dataset_name}.txt"
        rul_file = self.data_dir / f"RUL_{dataset_name}.txt"
        
        # Column names
        all_cols = self.config.index_cols + self.config.setting_cols + self.config.sensor_cols
        
        # Load data
        train_df = pd.read_csv(train_file, sep=r'\s+', header=None, names=all_cols)
        test_df = pd.read_csv(test_file, sep=r'\s+', header=None, names=all_cols)
        rul_df = pd.read_csv(rul_file, sep=r'\s+', header=None, names=['RUL'])
        
        return train_df, test_df, rul_df
    
    def add_rul(self, df: pd.DataFrame, max_rul: Optional[int] = None) -> pd.DataFrame:
        """
        Add Remaining Useful Life (RUL) column to dataframe.
        
        Args:
            df: Input dataframe
            max_rul: Maximum RUL value for clipping
            
        Returns:
            Dataframe with RUL column
        """
        if max_rul is None:
            max_rul = self.config.max_rul
        
        df = df.copy()
        
        # Calculate RUL for each unit
        max_cycles = df.groupby('unit_id')['cycle'].max().reset_index()
        max_cycles.columns = ['unit_id', 'max_cycle']
        
        df = df.merge(max_cycles, on='unit_id', how='left')
        df['RUL'] = df['max_cycle'] - df['cycle']
        df.drop('max_cycle', axis=1, inplace=True)
        
        # Clip RUL to max value
        df['RUL'] = df['RUL'].clip(upper=max_rul)
        
        return df
    
    def add_anomaly_labels(
        self,
        df: pd.DataFrame,
        threshold: Optional[int] = None
    ) -> pd.DataFrame:
        """
        Add binary anomaly labels based on RUL threshold.
        
        Args:
            df: Input dataframe with RUL column
            threshold: RUL threshold for anomaly (cycles before failure)
            
        Returns:
            Dataframe with anomaly column
        """
        if threshold is None:
            threshold = self.config.rul_threshold
        
        df = df.copy()
        df['anomaly'] = (df['RUL'] <= threshold).astype(int)
        
        return df
    
    def get_feature_columns(self) -> List[str]:
        """
        Get list of feature columns (settings + sensors).
        
        Returns:
            List of feature column names
        """
        return self.config.setting_cols + self.config.sensor_cols
    
    def remove_constant_features(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, List[str]]:
        """
        Remove features with constant values.
        
        Args:
            df: Input dataframe
            
        Returns:
            Tuple of (filtered dataframe, list of removed columns)
        """
        feature_cols = self.get_feature_columns()
        std_values = df[feature_cols].std()
        constant_cols = std_values[std_values == 0].index.tolist()
        
        if constant_cols:
            df = df.drop(columns=constant_cols)
        
        return df, constant_cols


class DataPreprocessor:
    """
    Preprocessor for CMAPSS data including normalization and windowing.
    """
    
    def __init__(self, config: DataConfig):
        """
        Initialize preprocessor.
        
        Args:
            config: Data configuration
        """
        self.config = config
        self.scaler = None
        self.feature_columns = None
        
    def fit_scaler(self, df: pd.DataFrame, feature_columns: List[str]) -> None:
        """
        Fit scaler on training data (only normal samples).
        
        Args:
            df: Training dataframe
            feature_columns: List of feature columns to normalize
        """
        self.feature_columns = feature_columns
        
        # Filter only normal samples for fitting
        if 'anomaly' in df.columns:
            normal_df = df[df['anomaly'] == 0]
        else:
            normal_df = df
        
        # Select scaler
        if self.config.normalization_method == "standard":
            self.scaler = StandardScaler()
        elif self.config.normalization_method == "minmax":
            self.scaler = MinMaxScaler()
        elif self.config.normalization_method == "robust":
            self.scaler = RobustScaler()
        else:
            raise ValueError(f"Unknown normalization method: {self.config.normalization_method}")
        
        # Fit scaler
        self.scaler.fit(normal_df[feature_columns])
    
    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Transform data using fitted scaler.
        
        Args:
            df: Input dataframe
            
        Returns:
            Transformed dataframe
        """
        if self.scaler is None:
            raise ValueError("Scaler not fitted. Call fit_scaler first.")
        
        df = df.copy()
        df[self.feature_columns] = self.scaler.transform(df[self.feature_columns])
        
        return df
    
    def fit_transform(self, df: pd.DataFrame, feature_columns: List[str]) -> pd.DataFrame:
        """
        Fit scaler and transform data.
        
        Args:
            df: Input dataframe
            feature_columns: List of feature columns
            
        Returns:
            Transformed dataframe
        """
        self.fit_scaler(df, feature_columns)
        return self.transform(df)
    
    def save_scaler(self, filepath: Path) -> None:
        """
        Save fitted scaler to file.
        
        Args:
            filepath: Path to save scaler
        """
        if self.scaler is None:
            raise ValueError("Scaler not fitted.")
        
        filepath.parent.mkdir(parents=True, exist_ok=True)
        
        with open(filepath, 'wb') as f:
            pickle.dump({
                'scaler': self.scaler,
                'feature_columns': self.feature_columns,
                'normalization_method': self.config.normalization_method
            }, f)
    
    def load_scaler(self, filepath: Path) -> None:
        """
        Load fitted scaler from file.
        
        Args:
            filepath: Path to scaler file
        """
        with open(filepath, 'rb') as f:
            data = pickle.load(f)
        
        self.scaler = data['scaler']
        self.feature_columns = data['feature_columns']
    
    def create_sliding_windows(
        self,
        df: pd.DataFrame,
        feature_columns: List[str],
        window_size: Optional[int] = None,
        stride: Optional[int] = None
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Create sliding windows from time series data.
        
        Args:
            df: Input dataframe
            feature_columns: List of feature columns
            window_size: Size of sliding window
            stride: Stride for sliding window
            
        Returns:
            Tuple of (windows, labels, unit_ids)
            - windows: shape (num_windows, window_size, num_features)
            - labels: shape (num_windows,) - anomaly labels
            - unit_ids: shape (num_windows,) - unit identifiers
        """
        if window_size is None:
            window_size = self.config.window_size
        if stride is None:
            stride = self.config.stride
        
        windows = []
        labels = []
        unit_ids = []
        
        # Process each unit separately
        for unit_id in df['unit_id'].unique():
            unit_df = df[df['unit_id'] == unit_id].sort_values('cycle')
            
            # Extract features and labels
            features = unit_df[feature_columns].values
            unit_labels = unit_df['anomaly'].values if 'anomaly' in unit_df.columns else np.zeros(len(unit_df))
            
            # Create windows
            for i in range(0, len(features) - window_size + 1, stride):
                window = features[i:i + window_size]
                # Label is the label of the last time step in the window
                label = unit_labels[i + window_size - 1]
                
                windows.append(window)
                labels.append(label)
                unit_ids.append(unit_id)
        
        return np.array(windows), np.array(labels), np.array(unit_ids)
    
    def create_aggregated_features(
        self,
        df: pd.DataFrame,
        feature_columns: List[str],
        window_size: Optional[int] = None,
        stride: Optional[int] = None,
        agg_functions: Optional[List[str]] = None
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Create aggregated features from sliding windows for classical ML models.
        
        Args:
            df: Input dataframe
            feature_columns: List of feature columns
            window_size: Size of sliding window
            stride: Stride for sliding window
            agg_functions: List of aggregation functions
            
        Returns:
            Tuple of (aggregated_features, labels)
        """
        if window_size is None:
            window_size = self.config.window_size
        if stride is None:
            stride = self.config.stride
        if agg_functions is None:
            agg_functions = ['mean', 'std', 'min', 'max']
        
        # First create windows
        windows, labels, _ = self.create_sliding_windows(
            df, feature_columns, window_size, stride
        )
        
        # Aggregate each window
        aggregated = []
        
        for window in windows:
            features = []
            
            for func in agg_functions:
                if func == 'mean':
                    features.extend(np.mean(window, axis=0))
                elif func == 'std':
                    features.extend(np.std(window, axis=0))
                elif func == 'min':
                    features.extend(np.min(window, axis=0))
                elif func == 'max':
                    features.extend(np.max(window, axis=0))
                elif func == 'median':
                    features.extend(np.median(window, axis=0))
                elif func == 'skew':
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore", RuntimeWarning)
                        features.extend(skew(window, axis=0, nan_policy='omit'))
                elif func == 'kurtosis':
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore", RuntimeWarning)
                        features.extend(kurtosis(window, axis=0, nan_policy='omit'))
                else:
                    raise ValueError(f"Unknown aggregation function: {func}")
            
            aggregated.append(features)
        
        aggregated = np.nan_to_num(
            np.array(aggregated, dtype=np.float32),
            nan=0.0,
            posinf=0.0,
            neginf=0.0
        )
        
        return aggregated, labels


def prepare_data_for_training(
    config: DataConfig,
    dataset_name: Optional[str] = None,
    return_test: bool = True
) -> Dict:
    """
    Complete data preparation pipeline.
    
    Args:
        config: Data configuration
        dataset_name: Dataset name
        return_test: Whether to return test data
        
    Returns:
        Dictionary containing prepared data
    """
    # Initialize loader and preprocessor
    loader = CMAPSSDataLoader(config)
    preprocessor = DataPreprocessor(config)
    
    # Load data
    train_df, test_df, rul_df = loader.load_data(dataset_name)
    
    # Add RUL to train data
    train_df = loader.add_rul(train_df)
    
    # Add anomaly labels
    train_df = loader.add_anomaly_labels(train_df)
    
    # Remove constant features
    train_df, constant_cols = loader.remove_constant_features(train_df)
    if constant_cols:
        test_df = test_df.drop(columns=constant_cols)
    
    # Get feature columns
    feature_columns = [col for col in loader.get_feature_columns() if col not in constant_cols]
    
    # Fit and transform training data
    train_df = preprocessor.fit_transform(train_df, feature_columns)
    
    # Create windows for training
    train_windows, train_labels, train_unit_ids = preprocessor.create_sliding_windows(
        train_df, feature_columns
    )
    
    result = {
        'train_windows': train_windows,
        'train_labels': train_labels,
        'train_unit_ids': train_unit_ids,
        'train_df': train_df,
        'feature_columns': feature_columns,
        'preprocessor': preprocessor,
        'constant_cols': constant_cols
    }
    
    if return_test:
        # For test data, we need to add RUL from the RUL file
        # The test data ends before failure, so we use the provided RUL values
        test_df['unit_id_test'] = test_df['unit_id']
        
        # Get max cycle for each test unit
        max_test_cycles = test_df.groupby('unit_id')['cycle'].max().reset_index()
        max_test_cycles.columns = ['unit_id', 'max_cycle']
        max_test_cycles['RUL_at_end'] = rul_df['RUL'].values
        
        # Merge and calculate RUL for all cycles
        test_df = test_df.merge(max_test_cycles, on='unit_id', how='left')
        test_df['RUL'] = test_df['max_cycle'] - test_df['cycle'] + test_df['RUL_at_end']
        test_df.drop(['max_cycle', 'RUL_at_end'], axis=1, inplace=True)
        
        # Clip RUL
        test_df['RUL'] = test_df['RUL'].clip(upper=config.max_rul)
        
        # Add anomaly labels
        test_df = loader.add_anomaly_labels(test_df)
        
        # Transform test data
        test_df = preprocessor.transform(test_df)
        
        # Create windows for test
        test_windows, test_labels, test_unit_ids = preprocessor.create_sliding_windows(
            test_df, feature_columns
        )
        
        result.update({
            'test_windows': test_windows,
            'test_labels': test_labels,
            'test_unit_ids': test_unit_ids,
            'test_df': test_df
        })
    
    return result
