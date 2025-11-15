"""
Normalization Module - Implements 3 normalization methods using NumPy
All methods use fit-transform pattern: calculate params on train, apply to test
"""

from typing import Tuple
import numpy as np


def z_score_normalize(
    X_train: np.ndarray, 
    X_test: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Z-Score (Standard) Normalization: (X - mean) / std
    Centers data around 0 with standard deviation of 1.
    
    Args:
        X_train: Training data (n_samples, n_features)
        X_test: Test data (n_samples, n_features)
    
    Returns:
        Tuple of (normalized_train, normalized_test)
    """
    # Calculate mean and std from training data only
    mean = np.mean(X_train, axis=0)  # Shape: (n_features,)
    std = np.std(X_train, axis=0)    # Shape: (n_features,)
    
    # Handle edge case: if std is 0, set to 1 to avoid division by zero
    std = np.where(std == 0, 1, std)
    
    # Apply same transformation to both train and test
    X_train_norm = (X_train - mean) / std
    X_test_norm = (X_test - mean) / std
    
    return X_train_norm, X_test_norm


def min_max_normalize(
    X_train: np.ndarray, 
    X_test: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Min-Max Normalization: (X - min) / (max - min)
    Scales data to [0, 1] range.
    
    Args:
        X_train: Training data (n_samples, n_features)
        X_test: Test data (n_samples, n_features)
    
    Returns:
        Tuple of (normalized_train, normalized_test)
    """
    # Calculate min and max from training data only
    min_val = np.min(X_train, axis=0)  # Shape: (n_features,)
    max_val = np.max(X_train, axis=0)  # Shape: (n_features,)
    
    # Calculate range
    range_val = max_val - min_val
    
    # Handle edge case: if range is 0, set to 1 to avoid division by zero
    range_val = np.where(range_val == 0, 1, range_val)
    
    # Apply same transformation to both train and test
    X_train_norm = (X_train - min_val) / range_val
    X_test_norm = (X_test - min_val) / range_val
    
    # Clip test data to [0, 1] in case test values exceed train range
    X_test_norm = np.clip(X_test_norm, 0, 1)
    
    return X_train_norm, X_test_norm


def iqr_normalize(
    X_train: np.ndarray, 
    X_test: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """
    IQR (Interquartile Range) Normalization: (X - Q1) / (Q3 - Q1)
    Robust to outliers, scales based on middle 50% of data.
    
    Args:
        X_train: Training data (n_samples, n_features)
        X_test: Test data (n_samples, n_features)
    
    Returns:
        Tuple of (normalized_train, normalized_test)
    """
    # Calculate Q1 (25th percentile) and Q3 (75th percentile) from training data
    Q1 = np.percentile(X_train, 25, axis=0)  # Shape: (n_features,)
    Q3 = np.percentile(X_train, 75, axis=0)  # Shape: (n_features,)
    
    # Calculate IQR
    IQR = Q3 - Q1
    
    # Handle edge case: if IQR is 0, set to 1 to avoid division by zero
    IQR = np.where(IQR == 0, 1, IQR)
    
    # Apply same transformation to both train and test
    X_train_norm = (X_train - Q1) / IQR
    X_test_norm = (X_test - Q1) / IQR
    
    # Clip extreme outliers to [-3, 3] range for stability
    X_train_norm = np.clip(X_train_norm, -3, 3)
    X_test_norm = np.clip(X_test_norm, -3, 3)
    
    return X_train_norm, X_test_norm


def normalize_data(
    X_train: np.ndarray,
    X_test: np.ndarray,
    method: str
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Unified normalization interface.
    
    Args:
        X_train: Training data
        X_test: Test data
        method: Normalization method ('zscore', 'minmax', or 'iqr')
    
    Returns:
        Tuple of (normalized_train, normalized_test)
    """
    if method == 'zscore':
        return z_score_normalize(X_train, X_test)
    elif method == 'minmax':
        return min_max_normalize(X_train, X_test)
    elif method == 'iqr':
        return iqr_normalize(X_train, X_test)
    else:
        raise ValueError(f"Unknown normalization method: {method}")