"""
Main Entry Point - K-Means & KNN Text Classification Project

Only handles setup, user prompts, and orchestration.
"""

import numpy as np
from datetime import datetime
import sys

from src.data_generator import get_user_inputs, generate_training_dataset, generate_test_samples
from src.vectorizer import load_vectorizer
from src.ml_models import kmeans_cluster
from src.utils.analysis import analyze_clustering
from src.runner import run_knn_evaluation_matrix
from src.results_generator import generate_results_section, save_run_to_history, get_last_n_runs, update_readme_with_results

def main():
    print("\n" + "=" * 70)
    print(" K-MEANS & KNN TEXT CLASSIFICATION PROJECT")
    print(" Demonstrating Unsupervised vs Supervised Learning")
    print("=" * 70)
    start_time = datetime.now()
    np.random.seed(42)

    try:
        # 1. Get User Inputs
        train_count, test_count, domain = get_user_inputs()

        # 2. Generate Training Dataset
        print("[*] Generating training dataset...")
        train_sentences, train_labels_true = generate_training_dataset(train_count, domain)

        # 3. Vectorize Training Data
        vectorizer = load_vectorizer()
        print("[*] Converting sentences to vectors...")
        train_vectors = vectorizer.vectorize_sentences(train_sentences)

        # 4. K-Means Clustering
        print("[*] Running K-Means clustering (k=3)...")
        cluster_labels, centroids = kmeans_cluster(train_vectors, k=3)
        clustering_analysis = analyze_clustering(train_sentences, train_labels_true, cluster_labels)

        # 5. Generate Test Samples
        print(f"[*] Generating {test_count} test sentences...")
        test_sentences, test_labels_expected = generate_test_samples(test_count, domain)
        test_vectors = vectorizer.vectorize_sentences(test_sentences)

        # 6. Run KNN Evaluation Matrix
        print("[*] Running KNN classification matrix (54 configurations)...")
        knn_results = run_knn_evaluation_matrix(
            train_vectors=train_vectors,
            train_labels_true=train_labels_true,
            train_labels_kmeans=cluster_labels,
            test_vectors=test_vectors,
            test_sentences=test_sentences,
            test_labels_expected=test_labels_expected,
            clustering_analysis=clustering_analysis
        )

        # 7. Calculate execution time
        end_time = datetime.now()
        execution_time = (end_time - start_time).total_seconds()

        # 8. Prepare run data (without results_section yet - we need run_number first)
        run_data = {
            'timestamp': datetime.now().isoformat(),
            'domain': domain,
            'train_count': train_count,
            'test_count': test_count,
            'kmeans_accuracy': clustering_analysis['accuracy'],
            'execution_time': execution_time
        }

        # 9. Get current run number (before saving)
        last_runs = get_last_n_runs(n=100)  # Get all runs to determine next number
        run_number = len(last_runs) + 1

        # 10. Generate results section for this run
        print("[*] Generating results section...")
        results_section = generate_results_section(
            run_number=run_number,
            domain=domain,
            train_count=train_count,
            test_count=test_count,
            train_sentences=train_sentences,
            train_labels=train_labels_true,
            clustering_analysis=clustering_analysis,
            test_sentences=test_sentences,
            test_labels_expected=test_labels_expected,
            knn_results=knn_results,
            vector_size=train_vectors.shape[1],
            execution_time=execution_time
        )

        # 11. Save run to history (with results section)
        print("[*] Saving run to history...")
        save_run_to_history(run_data, results_section)

        # 12. Get last 2 runs and update README
        print("[*] Updating README.md with last 2 runs...")
        last_2_runs = get_last_n_runs(n=2)

        # Extract results sections from last 2 runs
        results_sections = [run['results_section'] for run in last_2_runs if 'results_section' in run]

        # Update README with results
        update_readme_with_results(results_sections)
        print(f"[OK] README.md updated with last {len(results_sections)} run(s)")

        print("\n" + "=" * 70)
        print("[SUCCESS] PROJECT COMPLETED SUCCESSFULLY!")
        print(f"[TIME] Total execution time: {execution_time:.2f} seconds")
        print(f"[INFO] This was Run #{run_number}")
        print("[DONE] Open README.md to see the full analysis and learning insights!")
        print(f"[NOTE] The last {min(len(last_2_runs), 2)} run(s) are displayed in README.md")
        print("=" * 70 + "\n")

    except KeyboardInterrupt:
        print("\n\n[WARNING] Process interrupted by user")
        sys.exit(1)

    except Exception as e:
        print(f"\n\n[ERROR] Error occurred: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

if __name__ == "__main__":
    main()
