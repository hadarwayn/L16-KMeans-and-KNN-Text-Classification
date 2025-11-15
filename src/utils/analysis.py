"""
Analysis Module - Analyze clustering/classification results and generate README
Includes clustering evaluation, result formatting, and comprehensive documentation
"""

from typing import List, Dict, Tuple
import numpy as np
from collections import Counter


def analyze_clustering(
    sentences: List[str],
    true_labels: List[str],
    cluster_labels: np.ndarray
) -> Dict:
    """
    Analyze K-Means clustering quality against true labels.
    
    Args:
        sentences: Original sentences
        true_labels: Human-defined category labels
        cluster_labels: K-Means cluster assignments (0, 1, 2)
    
    Returns:
        Dictionary with analysis results
    """
    # Map clusters to best-matching categories
    cluster_to_category = _map_clusters_to_categories(true_labels, cluster_labels)
    
    # Convert cluster IDs to predicted categories
    predicted_labels = [cluster_to_category[c] for c in cluster_labels]
    
    # Calculate accuracy
    correct = sum(1 for true, pred in zip(true_labels, predicted_labels) if true == pred)
    accuracy = (correct / len(true_labels)) * 100
    
    # Generate confusion matrix
    categories = sorted(set(true_labels))
    confusion = generate_confusion_matrix(true_labels, predicted_labels, categories)
    
    # Identify misclassifications
    misclassified = []
    for i, (sentence, true, pred, cluster) in enumerate(
        zip(sentences, true_labels, predicted_labels, cluster_labels)
    ):
        if true != pred:
            misclassified.append({
                'index': i,
                'sentence': sentence,
                'true_category': true,
                'predicted_category': pred,
                'cluster_id': int(cluster)
            })
    
    return {
        'accuracy': accuracy,
        'cluster_mapping': cluster_to_category,
        'confusion_matrix': confusion,
        'categories': categories,
        'misclassified': misclassified,
        'total_samples': len(sentences),
        'correct_predictions': correct
    }


def _map_clusters_to_categories(
    true_labels: List[str],
    cluster_labels: np.ndarray
) -> Dict[int, str]:
    """
    Find best mapping from cluster IDs to category names.
    Uses majority vote: each cluster mapped to its most common category.
    
    Args:
        true_labels: True category labels
        cluster_labels: Cluster assignments
    
    Returns:
        Dictionary mapping cluster_id -> category_name
    """
    mapping = {}
    
    for cluster_id in range(3):
        # Get all labels for this cluster
        cluster_mask = (cluster_labels == cluster_id)
        labels_in_cluster = [true_labels[i] for i in range(len(true_labels)) if cluster_mask[i]]
        
        if labels_in_cluster:
            # Most common label in this cluster
            most_common = Counter(labels_in_cluster).most_common(1)[0][0]
            mapping[cluster_id] = most_common
        else:
            mapping[cluster_id] = "Unknown"
    
    return mapping


def generate_confusion_matrix(
    true_labels: List[str],
    predicted_labels: List[str],
    categories: List[str]
) -> np.ndarray:
    """
    Generate confusion matrix for classification results.
    
    Args:
        true_labels: True labels
        predicted_labels: Predicted labels
        categories: List of category names (sorted)
    
    Returns:
        Confusion matrix (n_categories, n_categories)
    """
    n = len(categories)
    matrix = np.zeros((n, n), dtype=int)
    
    cat_to_idx = {cat: i for i, cat in enumerate(categories)}
    
    for true, pred in zip(true_labels, predicted_labels):
        true_idx = cat_to_idx[true]
        pred_idx = cat_to_idx[pred]
        matrix[true_idx, pred_idx] += 1
    
    return matrix


def format_confusion_matrix_markdown(
    matrix: np.ndarray,
    categories: List[str]
) -> str:
    """Format confusion matrix as markdown table."""
    lines = []
    
    # Header
    header = "| True \\ Predicted |" + " | ".join(categories) + " |"
    separator = "|" + "|".join(["---"] * (len(categories) + 1)) + "|"
    
    lines.append(header)
    lines.append(separator)
    
    # Rows
    for i, cat in enumerate(categories):
        row = f"| **{cat}** |" + " | ".join(str(matrix[i, j]) for j in range(len(categories))) + " |"
        lines.append(row)
    
    return "\n".join(lines)


def calculate_accuracy(true: np.ndarray, predicted: np.ndarray) -> float:
    """Calculate classification accuracy as percentage."""
    correct = np.sum(true == predicted)
    total = len(true)
    return (correct / total) * 100 if total > 0 else 0.0