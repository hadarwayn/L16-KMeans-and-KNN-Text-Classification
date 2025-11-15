"""
Distance Metrics Module - Implements 3 distance metrics using NumPy vectorization
All metrics calculate pairwise distances between test and train samples
"""

import numpy as np


def euclidean_distance(test: np.ndarray, train: np.ndarray) -> np.ndarray:
    """
    Euclidean Distance (L2 norm): sqrt(sum((x - y)^2))
    The "straight line" distance between two points.
    
    Args:
        test: Test samples (n_test, n_features)
        train: Train samples (n_train, n_features)
    
    Returns:
        Distance matrix (n_test, n_train)
    """
    # Using broadcasting to compute all pairwise distances at once
    # test[:, np.newaxis, :] shape: (n_test, 1, n_features)
    # train[np.newaxis, :, :] shape: (1, n_train, n_features)
    # Subtraction broadcasts to: (n_test, n_train, n_features)
    
    # Calculate differences
    diff = test[:, np.newaxis, :] - train[np.newaxis, :, :]
    
    # Euclidean: sqrt(sum of squared differences)
    distances = np.sqrt(np.sum(diff ** 2, axis=2))
    
    return distances


def manhattan_distance(test: np.ndarray, train: np.ndarray) -> np.ndarray:
    """
    Manhattan Distance (L1 norm): sum(|x - y|)
    The "city block" distance (like walking on a grid).
    
    Args:
        test: Test samples (n_test, n_features)
        train: Train samples (n_train, n_features)
    
    Returns:
        Distance matrix (n_test, n_train)
    """
    # Using broadcasting (same as euclidean)
    diff = test[:, np.newaxis, :] - train[np.newaxis, :, :]
    
    # Manhattan: sum of absolute differences
    distances = np.sum(np.abs(diff), axis=2)
    
    return distances


def chebyshev_distance(test: np.ndarray, train: np.ndarray) -> np.ndarray:
    """
    Chebyshev Distance (L∞ norm): max(|x - y|)
    The maximum difference in any single dimension.
    
    Args:
        test: Test samples (n_test, n_features)
        train: Train samples (n_train, n_features)
    
    Returns:
        Distance matrix (n_test, n_train)
    """
    # Using broadcasting (same as euclidean)
    diff = test[:, np.newaxis, :] - train[np.newaxis, :, :]
    
    # Chebyshev: maximum absolute difference across all dimensions
    distances = np.max(np.abs(diff), axis=2)
    
    return distances


def calculate_distances(
    test: np.ndarray,
    train: np.ndarray,
    metric: str
) -> np.ndarray:
    """
    Unified distance calculation interface.
    
    Args:
        test: Test samples (n_test, n_features)
        train: Train samples (n_train, n_features)
        metric: Distance metric ('euclidean', 'manhattan', or 'chebyshev')
    
    Returns:
        Distance matrix (n_test, n_train)
    """
    if metric == 'euclidean':
        return euclidean_distance(test, train)
    elif metric == 'manhattan':
        return manhattan_distance(test, train)
    elif metric == 'chebyshev':
        return chebyshev_distance(test, train)
    else:
        raise ValueError(f"Unknown distance metric: {metric}")