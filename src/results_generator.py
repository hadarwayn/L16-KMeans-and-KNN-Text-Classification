"""
Results Generator - Generates only the results sections for README
Appends to existing static README with run-specific results
"""

from datetime import datetime
from src.utils.analysis import format_confusion_matrix_markdown
import numpy as np
from collections import defaultdict, Counter
import json
import os

def generate_results_section(
    run_number,
    domain,
    train_count,
    test_count,
    train_sentences,
    train_labels,
    clustering_analysis,
    test_sentences,
    test_labels_expected,
    knn_results,
    vector_size,
    execution_time
):
    """Generates ONLY the results section for a single run."""
    out = []

    domain_names = {
        '1': 'Sentiment (Positive/Negative/Neutral)',
        '2': 'Emotions (Happy/Sad/Angry)',
        '3': 'Categories (Animals/Vehicles/Technology)',
        '4': 'Weather (Sunny/Rainy/Snowy)',
        '5': 'Activities (Sports/Reading/Cooking)'
    }

    # --- Run Header ---
    out.append(f"### 🔬 Run #{run_number} - {datetime.now().strftime('%B %d, %Y at %H:%M')}")
    out.append("")
    out.append("#### Configuration")
    out.append("")
    out.append(f"- **Domain**: {domain_names.get(domain, 'Unknown')}")
    out.append(f"- **Training Sentences**: {train_count}")
    out.append(f"- **Test Sentences**: {test_count}")
    out.append(f"- **Vector Dimensions**: {vector_size}D")
    out.append(f"- **Execution Time**: {execution_time:.2f} seconds")
    out.append("")

    # --- Dataset Sample ---
    out.append("#### 📊 Dataset Sample")
    out.append("")
    out.append("| Category | Training Examples |")
    out.append("|----------|-------------------|")
    for category in clustering_analysis['categories']:
        examples = [s for s, l in zip(train_sentences, train_labels) if l == category][:2]
        examples_str = "<br>".join([f'"{ex}"' for ex in examples])
        out.append(f"| **{category}** | {examples_str} |")
    out.append("")

    # --- K-Means Results ---
    out.append("#### ✅ K-Means Clustering Results")
    out.append("")
    out.append(f"- **Clustering Accuracy**: **{clustering_analysis['accuracy']:.1f}%** ({clustering_analysis['correct_predictions']}/{clustering_analysis['total_samples']} correct)")
    out.append("")
    out.append("**Confusion Matrix:**")
    out.append("")
    out.append(format_confusion_matrix_markdown(clustering_analysis['confusion_matrix'], clustering_analysis['categories']))
    out.append("")

    if clustering_analysis['misclassified']:
        out.append("**Sample Misclassifications:**")
        out.append("")
        for miss in clustering_analysis['misclassified'][:3]:
            out.append(f"- \"{miss['sentence']}\" → True: **{miss['true_category']}**, Predicted: **{miss['predicted_category']}**")
        out.append("")

    # --- KNN Results ---
    out.append("#### 🎯 KNN Classification Results")
    out.append("")

    # Calculate accuracies
    knn_accuracies = []
    for config in knn_results['configurations']:
        correct = sum(1 for i, pred in enumerate(config['predictions_true']) if test_labels_expected[i] == pred)
        accuracy = (correct / len(test_labels_expected)) * 100 if len(test_labels_expected) > 0 else 0
        config_key = f"{config['normalization']}-{config['distance']}-k{config['k']}"
        knn_accuracies.append({
            'config': config_key,
            'normalization': config['normalization'],
            'distance': config['distance'],
            'k': config['k'],
            'accuracy': accuracy
        })

    knn_accuracies.sort(key=lambda x: x['accuracy'], reverse=True)

    # Sample Predictions Table
    out.append("**Sample Predictions** (first 5 test sentences):")
    out.append("")
    out.append("| Test Sentence | Expected | Best Config | Worst Config |")
    out.append("|:--------------|:---------|:------------|:-------------|")

    best_config = knn_accuracies[0]['config']
    worst_config = knn_accuracies[-1]['config']

    for i, result in enumerate(knn_results['results_by_sentence'][:5]):
        sent = result['sentence'][:40] + "..." if len(result['sentence']) > 40 else result['sentence']
        expected = result['expected']
        pred_best = result['predictions'].get(best_config, {}).get('true_label', 'N/A')
        pred_worst = result['predictions'].get(worst_config, {}).get('true_label', 'N/A')
        out.append(f"| \"{sent}\" | **{expected}** | {pred_best} | {pred_worst} |")
    out.append("")

    # --- Performance Analysis ---
    out.append("#### 📈 Performance Analysis")
    out.append("")

    best = knn_accuracies[0]
    worst = knn_accuracies[-1]

    out.append("**Best vs. Worst Configuration:**")
    out.append("")
    out.append("| Metric | Best | Worst | Difference |")
    out.append("|--------|------|-------|------------|")
    out.append(f"| **Configuration** | `{best['config']}` | `{worst['config']}` | — |")
    out.append(f"| **Accuracy** | **{best['accuracy']:.1f}%** | {worst['accuracy']:.1f}% | {best['accuracy'] - worst['accuracy']:.1f}pp |")
    out.append(f"| **Normalization** | {best['normalization']} | {worst['normalization']} | — |")
    out.append(f"| **Distance** | {best['distance']} | {worst['distance']} | — |")
    out.append(f"| **K Value** | {best['k']} | {worst['k']} | — |")
    out.append("")

    # Performance by category
    out.append("**Performance by Method:**")
    out.append("")

    # By normalization
    norm_stats = defaultdict(list)
    for result in knn_accuracies:
        norm_stats[result['normalization']].append(result['accuracy'])

    out.append("| Normalization | Avg Accuracy | Best | Worst |")
    out.append("|---------------|--------------|------|-------|")
    for norm in ['zscore', 'minmax', 'iqr']:
        if norm in norm_stats:
            accs = norm_stats[norm]
            out.append(f"| **{norm}** | {np.mean(accs):.1f}% | {np.max(accs):.1f}% | {np.min(accs):.1f}% |")
    out.append("")

    # By distance
    dist_stats = defaultdict(list)
    for result in knn_accuracies:
        dist_stats[result['distance']].append(result['accuracy'])

    out.append("| Distance Metric | Avg Accuracy | Best | Worst |")
    out.append("|-----------------|--------------|------|-------|")
    for dist in ['euclidean', 'manhattan', 'chebyshev']:
        if dist in dist_stats:
            accs = dist_stats[dist]
            out.append(f"| **{dist}** | {np.mean(accs):.1f}% | {np.max(accs):.1f}% | {np.min(accs):.1f}% |")
    out.append("")

    # By K value
    k_stats = defaultdict(list)
    for result in knn_accuracies:
        k_stats[result['k']].append(result['accuracy'])

    out.append("| K Value | Avg Accuracy | Interpretation |")
    out.append("|---------|--------------|----------------|")
    for k in [3, 5]:
        if k in k_stats:
            accs = k_stats[k]
            interp = "More sensitive to local patterns" if k == 3 else "Smoother, more stable predictions"
            out.append(f"| **k={k}** | {np.mean(accs):.1f}% | {interp} |")
    out.append("")

    # --- Top 10 Configurations ---
    out.append("**Top 10 Configurations:**")
    out.append("")
    out.append("| Rank | Configuration | Accuracy |")
    out.append("|------|---------------|----------|")
    for i, result in enumerate(knn_accuracies[:10], 1):
        out.append(f"| {i} | `{result['config']}` | **{result['accuracy']:.1f}%** |")
    out.append("")

    # --- Key Insights ---
    out.append("#### 💡 Key Insights")
    out.append("")
    out.append(f"1. **K-Means Performance**: Achieved {clustering_analysis['accuracy']:.1f}% accuracy without using labels")
    out.append(f"2. **Best KNN Config**: `{best['config']}` achieved {best['accuracy']:.1f}% accuracy")
    out.append(f"3. **Worst KNN Config**: `{worst['config']}` achieved {worst['accuracy']:.1f}% accuracy")
    out.append(f"4. **Performance Spread**: {best['accuracy'] - worst['accuracy']:.1f} percentage point difference between best and worst")

    # Determine best normalization
    best_norm = max(norm_stats.items(), key=lambda x: np.mean(x[1]))
    out.append(f"5. **Best Normalization**: **{best_norm[0]}** (avg: {np.mean(best_norm[1]):.1f}%)")

    # Determine best distance
    best_dist = max(dist_stats.items(), key=lambda x: np.mean(x[1]))
    out.append(f"6. **Best Distance Metric**: **{best_dist[0]}** (avg: {np.mean(best_dist[1]):.1f}%)")

    out.append("")
    out.append("---")
    out.append("")

    return "\n".join(out)


def save_run_to_history(run_data, results_section, max_runs=10):
    """Save run data and results section to history file, keeping last N runs."""
    history_file = 'run_history.json'

    # Load existing history
    if os.path.exists(history_file):
        with open(history_file, 'r', encoding='utf-8') as f:
            history = json.load(f)
    else:
        history = []

    # Add results section to run data
    run_data['results_section'] = results_section

    # Add new run
    history.append(run_data)

    # Keep only last N runs
    history = history[-max_runs:]

    # Save updated history
    with open(history_file, 'w', encoding='utf-8') as f:
        json.dump(history, f, indent=2, default=str)

    return len(history)


def get_last_n_runs(n=2):
    """Get the last N runs from history."""
    history_file = 'run_history.json'

    if not os.path.exists(history_file):
        return []

    with open(history_file, 'r', encoding='utf-8') as f:
        history = json.load(f)

    return history[-n:]


def update_readme_with_results(results_sections):
    """Update README.md by replacing the results section with new content."""
    readme_file = 'README.md'
    static_file = 'README_STATIC.md'

    # Read static content
    with open(static_file, 'r', encoding='utf-8') as f:
        static_content = f.read()

    # Combine static content with results
    full_content = static_content + "\n\n" + "\n\n".join(results_sections)

    # Write to README.md
    with open(readme_file, 'w', encoding='utf-8') as f:
        f.write(full_content)
