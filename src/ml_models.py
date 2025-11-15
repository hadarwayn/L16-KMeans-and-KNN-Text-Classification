"""
ML Models Module - Implements K-Means clustering and KNN classification
Both use NumPy vectorization for efficiency
"""

from typing import Tuple, Callable
import numpy as np
from collections import Counter


def kmeans_cluster(
    X: np.ndarray,
    k: int = 3,
    max_iters: int = 100,
    tol: float = 1e-4
) -> Tuple[np.ndarray, np.ndarray]:
    """
    K-Means clustering algorithm (unsupervised learning).
    
    Args:
        X: Data to cluster (n_samples, n_features)
        k: Number of clusters (default 3)
        max_iters: Maximum iterations (default 100)
        tol: Convergence tolerance (default 1e-4)
    
    Returns:
        Tuple of (cluster_labels, final_centroids)
        - cluster_labels: Array of cluster IDs (0, 1, or 2) for each sample
        - final_centroids: Final centroid positions (k, n_features)
    """
    n_samples, n_features = X.shape
    
    # Initialize centroids using k-means++ strategy
    centroids = _initialize_centroids_kmeans_plus_plus(X, k)
    
    labels = None
    
    for iteration in range(max_iters):
        # Step 1: Assign each point to nearest centroid
        # Calculate distances from all points to all centroids
        distances = np.linalg.norm(
            X[:, np.newaxis, :] - centroids[np.newaxis, :, :],
            axis=2
        )  # Shape: (n_samples, k)
        
        # Assign to nearest centroid
        new_labels = np.argmin(distances, axis=1)  # Shape: (n_samples,)
        
        # Step 2: Update centroids as mean of assigned points
        new_centroids = np.zeros((k, n_features))
        
        for cluster_id in range(k):
            cluster_mask = (new_labels == cluster_id)
            
            if np.sum(cluster_mask) > 0:
                # Calculate mean of points in this cluster
                new_centroids[cluster_id] = np.mean(X[cluster_mask], axis=0)
            else:
                # Handle empty cluster: keep old centroid
                new_centroids[cluster_id] = centroids[cluster_id]
        
        # Check for convergence
        centroid_shift = np.linalg.norm(new_centroids - centroids)
        
        if centroid_shift < tol:
            labels = new_labels
            centroids = new_centroids
            break
        
        # Update for next iteration
        labels = new_labels
        centroids = new_centroids
    
    return labels, centroids


def _initialize_centroids_kmeans_plus_plus(X: np.ndarray, k: int) -> np.ndarray:
    """
    K-means++ initialization: choose centroids that are far apart.
    
    Args:
        X: Data (n_samples, n_features)
        k: Number of centroids
    
    Returns:
        Initial centroids (k, n_features)
    """
    n_samples = X.shape[0]
    centroids = []
    
    # Choose first centroid randomly
    first_idx = np.random.randint(0, n_samples)
    centroids.append(X[first_idx])
    
    # Choose remaining centroids
    for _ in range(1, k):
        # Calculate distance to nearest existing centroid
        centroids_array = np.array(centroids)
        distances = np.min(
            np.linalg.norm(
                X[:, np.newaxis, :] - centroids_array[np.newaxis, :, :],
                axis=2
            ),
            axis=1
        )
        
        # Choose next centroid with probability proportional to distance squared
        probabilities = distances ** 2
        probabilities /= probabilities.sum()
        
        next_idx = np.random.choice(n_samples, p=probabilities)
        centroids.append(X[next_idx])
    
    return np.array(centroids)


def knn_classify(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    k: int,
    distance_fn: Callable
) -> np.ndarray:
    """
    K-Nearest Neighbors classification (supervised learning).
    
    Args:
        X_train: Training data (n_train, n_features)
        y_train: Training labels (n_train,) - can be strings or integers
        X_test: Test data (n_test, n_features)
        k: Number of neighbors to consider
        distance_fn: Distance function (callable)
    
    Returns:
        Predictions for test data (n_test,)
    """
    # Calculate all pairwise distances at once (vectorized)
    distances = distance_fn(X_test, X_train)  # Shape: (n_test, n_train)
    
    # Find k nearest neighbors for each test sample
    k_nearest_indices = np.argsort(distances, axis=1)[:, :k]  # Shape: (n_test, k)
    
    # Get labels of k nearest neighbors
    k_nearest_labels = np.take(y_train, k_nearest_indices)  # Shape: (n_test, k)
    
    # Majority vote for each test sample
    predictions = np.array([
        _majority_vote(labels) for labels in k_nearest_labels
    ])
    
    return predictions


def _majority_vote(labels: np.ndarray) -> any:
    """
    Return the most common label (majority vote).
    In case of tie, return first label alphabetically.
    
    Args:
        labels: Array of labels from k nearest neighbors
    
    Returns:
        Most common label
    """
    # Count occurrences
    counter = Counter(labels)
    
    # Get most common label(s)
    most_common = counter.most_common()
    
    # If tie, sort alphabetically and take first
    max_count = most_common[0][1]
    tied_labels = [label for label, count in most_common if count == max_count]
    
    return sorted(tied_labels)[0]