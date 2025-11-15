"""
Logic for running all KNN evaluation configurations.
"""

import numpy as np
from src.utils.normalization import normalize_data
from src.utils.metrics import calculate_distances
from src.ml_models import knn_classify

def run_knn_evaluation_matrix(
    train_vectors,
    train_labels_true,
    train_labels_kmeans,
    test_vectors,
    test_sentences,
    test_labels_expected,
    clustering_analysis
):
    """
    Run all 54 KNN configurations and collect results.
    Returns:
        Dictionary with all results.
    """
    normalization_methods = ['zscore', 'minmax', 'iqr']
    distance_metrics = ['euclidean', 'manhattan', 'chebyshev']
    k_values = [3, 5]

    cluster_mapping = clustering_analysis['cluster_mapping']
    train_labels_kmeans_str = np.array([cluster_mapping[c] for c in train_labels_kmeans])

    all_results = []
    config_count = 0
    total_configs = len(normalization_methods) * len(distance_metrics) * len(k_values) * 2

    for norm_method in normalization_methods:
        train_norm, test_norm = normalize_data(train_vectors, test_vectors, norm_method)
        for distance_metric in distance_metrics:
            distance_fn = lambda test, train: calculate_distances(test, train, distance_metric)
            for k in k_values:
                # KNN with true labels
                predictions_true = knn_classify(
                    train_norm, train_labels_true, test_norm, k, distance_fn
                )
                # KNN with k-means labels
                predictions_kmeans = knn_classify(
                    train_norm, train_labels_kmeans_str, test_norm, k, distance_fn
                )
                config_count += 2
                print(f" Progress: {config_count}/{total_configs} completed", end='\r')

                all_results.append({
                    'normalization': norm_method,
                    'distance': distance_metric,
                    'k': k,
                    'predictions_true': predictions_true,
                    'predictions_kmeans': predictions_kmeans
                })
    print()  # New line after progress

    # Organize results by test sentence
    organized_results = []
    for i, (sentence, expected_label) in enumerate(zip(test_sentences, test_labels_expected)):
        test_vec = test_vectors[i:i+1]
        kmeans_cluster_pred = knn_classify(
            train_vectors, train_labels_kmeans, test_vec, k=1,
            distance_fn=lambda t, tr: calculate_distances(t, tr, 'euclidean')
        )[0]
        kmeans_label = cluster_mapping[kmeans_cluster_pred]
        sentence_result = {
            'sentence': sentence,
            'expected': expected_label,
            'kmeans_pred': kmeans_label,
            'predictions': {}
        }
        for result in all_results:
            config_key = f"{result['normalization']}-{result['distance']}-k{result['k']}"
            sentence_result['predictions'][config_key] = {
                'true_label': result['predictions_true'][i],
                'kmeans_label': result['predictions_kmeans'][i]
            }
        organized_results.append(sentence_result)

    return {'results_by_sentence': organized_results, 'configurations': all_results}
