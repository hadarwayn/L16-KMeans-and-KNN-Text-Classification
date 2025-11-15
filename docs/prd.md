# Product Requirements Document (PRD)

## Project: L16 - K-Means & KNN Sentiment Classification on Text Sentences

**Version:** 2.0  
**Status:** Ready for Implementation  
**Created:** November 2025  
**Environment:** WSL (Ubuntu on Windows), UV Virtual Environment

---

## 1. Project Overview

This educational project demonstrates the fundamental differences between **unsupervised learning (K-Means clustering)** and **supervised learning (K-Nearest Neighbors classification)** by applying both algorithms to a synthetic text dataset. 

The core educational value lies in:
- Understanding how machines "read" semantic meaning through vector representations (Word2Vec)
- Observing how preprocessing choices (normalization, distance metrics) dramatically affect classification outcomes
- Comparing unsupervised clustering results against human-defined categories
- Analyzing why algorithms succeed or fail at categorizing text

The project generates **54 distinct classification scenarios** by systematically varying:
- 3 Normalization methods
- 3 Distance metrics  
- 2 K values (k=3, k=5)
- 3 Classification approaches (True Labels, K-Means Clusters, Comparison)

All results are automatically documented in a comprehensive, non-technical README.md that explains the methodology, results, and learning insights.

---

## 2. Educational Objectives

### Primary Learning Goals:
1. **Understand Vector Representation**: Learn how text is converted to numerical vectors that capture semantic meaning
2. **Experience Unsupervised Learning**: See how K-Means groups data without human labels
3. **Master Supervised Learning**: Understand how KNN classifies based on labeled training data
4. **Discover Preprocessing Impact**: Observe how normalization and distance metrics change results
5. **Develop ML Intuition**: Analyze why certain configurations succeed or fail

### Measurable Outcomes:
- Generate and vectorize a categorized sentence dataset of user-defined size
- Successfully cluster sentences using K-Means (k=3) and evaluate clustering quality
- Execute 54 KNN classification runs with different parameter combinations
- Produce detailed analysis explaining classification patterns and misclassifications
- Create a GitHub-ready, professionally documented project

---

## 3. Target Users and Real-World Applications

| User Type | Use Case | Benefit |
|-----------|----------|---------|
| **AI Course Students** | Hands-on ML fundamentals lab | Practical understanding of clustering vs classification |
| **Data Science Beginners** | Text analysis learning project | See how preprocessing affects model performance |
| **NLP Developers** | Rapid prototyping baseline | Quick sentiment/category classification proof-of-concept |
| **Technical Interviewers** | Portfolio demonstration | Shows understanding of ML fundamentals and NumPy optimization |
| **Research Assistants** | Document categorization starter | Foundation for research paper classification systems |

**Real-World Analogies:**
- Customer review sentiment analysis (Positive/Negative/Neutral)
- Support ticket categorization (Bug/Feature/Question)
- News article classification (Politics/Sports/Technology)
- Email filtering (Important/Spam/Promotional)

---

## 4. Functional Requirements

### 4.1 Dataset Generation (Task 1.1)

**User Inputs Required:**
1. **Sentence Count [x]**: Total number of training sentences to generate
   - Validation: Integer, minimum 9, maximum 1000
   - Recommendation: 30-100 for optimal learning
   
2. **Subject Domain Selection**: Choose from 5 predefined domains
   - Option 1: **Sentiment** (Positive / Negative / Neutral)
   - Option 2: **Emotions** (Happy / Sad / Angry)
   - Option 3: **Categories** (Animals / Vehicles / Technology)
   - Option 4: **Weather** (Sunny / Rainy / Snowy)
   - Option 5: **Activities** (Sports / Reading / Cooking)

**Generation Rules:**
- Divide [x] sentences equally across the 3 categories (x/3 each)
- Use template-based generation with randomized elements to ensure:
  - Category 1 sentences have distinct semantic patterns
  - Category 2 sentences have distinct semantic patterns
  - Category 3 sentences have distinct semantic patterns
- Store original sentence text and true category label for each

**Output:**
- Training dataset: List of [x] sentences with true labels
- Category distribution summary

---

### 4.2 K-Means Clustering Evaluation (Task 1.2)

**Process:**
1. Vectorize all training sentences using Word2Vec (average of word vectors)
2. Apply K-Means clustering with k=3
3. Assign each sentence to a cluster (0, 1, or 2)
4. Compare cluster assignments to true category labels

**Analysis Requirements:**
- Calculate clustering accuracy (percentage of correct matches)
- Identify misclassified sentences
- Explain reasons for misclassifications:
  - Semantic similarity between categories
  - Ambiguous word choices
  - Vector representation limitations
  - Random initialization effects

**Output:**
- Cluster assignment for each training sentence
- Confusion matrix (True Categories vs K-Means Clusters)
- Written analysis of clustering quality

---

### 4.3 Sample Sentence Generation (Task 2.1)

**User Input:**
- **Sample Count [k]**: Number of new sentences to classify
  - Validation: Integer, minimum 3, maximum 50
  - Recommendation: 10-20 for clear result visualization

**Generation Rules:**
- Generate [k] new sentences from the SAME subject domain as training data
- Use similar templates but different specific words to create realistic test cases
- Store expected category for validation (not used in KNN, only for result analysis)

**Output:**
- Test dataset: List of [k] sentences with expected categories (for analysis only)

---

### 4.4 KNN Classification Matrix (Task 2.2)

**Classification Framework:**

The project evaluates **54 distinct classification scenarios** organized as:

| Parameter | Options | Count |
|-----------|---------|-------|
| **Normalization** | Z-Score, Min-Max, IQR-based | 3 |
| **Distance Metric** | Euclidean (L2), Manhattan (L1), Chebyshev (L∞) | 3 |
| **K Value** | k=3, k=5 | 2 |
| **Reference Label** | True Categories, K-Means Clusters, Both | 3 approaches |

**Total Configurations:** 3 × 3 × 2 = 18 parameter combinations × 3 labeling approaches = 54 results

**For Each Configuration:**
1. Normalize training vectors using selected method
2. Normalize test vectors using SAME normalization parameters
3. Calculate distances using selected metric
4. Find K nearest neighbors
5. Assign category based on majority vote
6. Record prediction for each test sentence

**Classification Approaches:**
- **Approach 1**: KNN using True Category Labels from training data
- **Approach 2**: KNN using K-Means Cluster IDs from training data
- **Approach 3**: Compare results from Approach 1 vs Approach 2

**Output Format:**

```
Test Sentence | Expected | K-Means | [Norm-Dist-k3] Category | [Norm-Dist-k3] Cluster | [Norm-Dist-k5] Category | [Norm-Dist-k5] Cluster
```

Example:
```
"I love sunny days" | Positive | Cluster_0 | Pos(ZScore-L2-k3) | C0(ZScore-L2-k3) | Pos(ZScore-L2-k5) | C0(ZScore-L2-k5)
```

Repeat for all 9 normalization-distance combinations.

---

### 4.5 Automatic README Generation (Task 2.3)

The program MUST automatically generate a complete README.md file containing:

**Required Sections (in order):**

1. **Project Title & Abstract**
   - Brief overview (3-4 sentences)
   - Learning objectives

2. **Project Overview & Goals**
   - Educational purpose
   - What the project demonstrates
   - Why it matters for ML learning

3. **Dataset Description**
   - User-selected domain
   - Number of training sentences
   - Category distribution
   - Example sentences from each category

4. **K-Means Clustering Results**
   - Clustering accuracy
   - Confusion matrix (visual table)
   - Analysis of correct/incorrect clusters
   - Explanation of misclassifications

5. **Test Data Description**
   - Number of test sentences
   - Expected categories
   - Example test sentences

6. **Methodology Explanations** (Non-technical friendly)
   - **Step 1: Text to Vectors (Word2Vec)**
     - What: Converting words to numbers
     - How: Averaging word vectors in a sentence
     - Why: Machines need numbers to understand meaning
   
   - **Step 2: Normalization Methods**
     - Z-Score: Centers data around average
     - Min-Max: Scales data to 0-1 range
     - IQR: Reduces impact of extreme values
   
   - **Step 3: Distance Metrics**
     - Euclidean: "As the crow flies" straight-line distance
     - Manhattan: "City block" walking distance
     - Chebyshev: Maximum difference in any dimension
   
   - **Step 4: K-Means Clustering**
     - Unsupervised grouping without labels
     - How it finds patterns automatically
   
   - **Step 5: KNN Classification**
     - Supervised prediction using labeled data
     - How "neighbors" vote on category

7. **KNN Classification Results**
   - Complete results table (all 54 scenarios)
   - Performance summary by configuration
   - Best-performing combinations
   - Worst-performing combinations

8. **Detailed Analysis**
   - Which normalization worked best and why
   - Which distance metric was most accurate and why
   - Effect of k=3 vs k=5
   - Comparison: True Labels vs K-Means Clusters as training reference
   - Sentence-level analysis of interesting cases

9. **Key Learnings**
   - What the results teach about ML
   - Surprising discoveries
   - Practical takeaways

10. **How to Run This Project**
    - Environment setup (UV installation)
    - Step-by-step execution instructions
    - Expected runtime

11. **Files and Structure**
    - Directory tree with explanations

12. **Requirements**
    - Python version
    - Dependencies list

13. **Author & License**

---

## 5. Technical Requirements

### 5.1 Technology Stack

**Mandatory Components:**
- **Python Version**: 3.10 or higher
- **Virtual Environment**: UV (required for multi-core package installation)
- **Primary Library**: NumPy (all array operations MUST be vectorized)
- **Text Processing**: Gensim (pre-trained Word2Vec model) OR custom lightweight mock
- **NO External APIs**: All processing must be local (no API keys, no token costs)

**UV Virtual Environment Setup:**
```bash
# UV Installation (if not already installed)
curl -LsSf https://astral.sh/uv/install.sh | sh

# Create project environment
uv venv

# Activate environment
source .venv/bin/activate  # WSL/Linux
.venv\Scripts\activate     # Windows PowerShell

# Install dependencies
uv pip install -r requirements.txt
```

### 5.2 Code Quality Standards

**CRITICAL: NumPy Vectorization**
- ❌ **NEVER** use basic Python loops for array operations: `for i in range(len(array))`
- ✅ **ALWAYS** use NumPy vectorized operations: `np.sum()`, `np.mean()`, `np.linalg.norm()`

**Example - WRONG:**
```python
distances = []
for test_vec in test_vectors:
    for train_vec in train_vectors:
        dist = 0
        for i in range(len(test_vec)):
            dist += (test_vec[i] - train_vec[i]) ** 2
        distances.append(dist ** 0.5)
```

**Example - CORRECT:**
```python
# Vectorized distance calculation (all at once)
distances = np.linalg.norm(test_vectors[:, np.newaxis, :] - train_vectors[np.newaxis, :, :], axis=2)
```

**File Size Limit:**
- Maximum 200 lines per file
- If exceeded, split into logical modules
- Use helper functions in `utils/` subdirectories

**Documentation Requirements:**
- Every function must have a docstring explaining:
  - Purpose
  - Parameters (with types)
  - Return value
  - Example usage (if non-obvious)
- Inline comments for complex NumPy operations
- Comments written for non-technical readers when possible

**Type Hints:**
```python
from typing import List, Tuple
import numpy as np

def calculate_distances(
    test_vectors: np.ndarray,  # shape: (n_test, n_features)
    train_vectors: np.ndarray,  # shape: (n_train, n_features)
    metric: str  # 'euclidean', 'manhattan', or 'chebyshev'
) -> np.ndarray:  # shape: (n_test, n_train)
    """Calculate distances between test and train vectors."""
    pass
```

### 5.3 Modular Architecture

**Required File Structure:**
```
L16/
├── main.py                      # Entry point, user interaction, orchestration
├── requirements.txt             # Exact versions (numpy==1.24.3)
├── .gitignore                   # Secrets, cache, venv
├── README.md                    # Auto-generated documentation
├── src/
│   ├── data_generator.py        # Sentence generation (Tasks 1.1, 2.1)
│   ├── vectorizer.py            # Word2Vec wrapper (Task 1.2)
│   ├── ml_models.py             # K-Means & KNN core (Tasks 1.2, 2.2)
│   └── utils/
│       ├── normalization.py     # 3 normalization methods
│       ├── metrics.py           # 3 distance metrics
│       └── analysis.py          # Result analysis & README generation
├── docs/
│   ├── PRD.md                   # This document
│   └── tasks.json               # Implementation task list
└── results/
    ├── clustering_results.txt   # K-Means output
    ├── knn_results.csv          # All 54 classification results
    └── examples/
        ├── dataset_sample.txt   # Training data samples
        └── test_sample.txt      # Test data samples
```

**Module Responsibilities:**

- **data_generator.py**: Sentence templates, randomization, category assignment
- **vectorizer.py**: Load Word2Vec model, convert sentences to vectors, handle missing words
- **ml_models.py**: K-Means implementation, KNN implementation (both NumPy-based)
- **normalization.py**: Z-Score, Min-Max, IQR functions (vectorized)
- **metrics.py**: Euclidean, Manhattan, Chebyshev distance functions (vectorized)
- **analysis.py**: Result aggregation, table formatting, README markdown generation

---

## 6. Performance Benchmarks

### 6.1 Execution Speed

**Target Performance:**
- Full execution (user input → final README): < 2 minutes
- Dataset generation (100 sentences): < 5 seconds
- Vectorization (100 sentences): < 10 seconds
- K-Means clustering: < 3 seconds
- Single KNN run (10 test samples): < 1 second
- All 54 KNN configurations: < 30 seconds
- README generation: < 5 seconds

**Optimization Requirements:**
- Vectorize ALL numpy operations (no loops)
- Pre-compute normalized training vectors once, reuse across configs
- Batch distance calculations (all test vs all train at once)
- Cache Word2Vec model in memory

### 6.2 Accuracy Expectations

**K-Means Clustering:**
- Expected accuracy: 60-80% (unsupervised, no guarantees)
- If < 50%: Regenerate dataset with more distinct categories

**KNN Classification:**
- Expected accuracy with True Labels: 70-95%
- Expected accuracy with K-Means Clusters: 60-85%
- Some misclassifications are EXPECTED and valuable for learning

---

## 7. Success Criteria

### Phase 1: Core Functionality ✓
- [ ] User can input sentence count and select domain
- [ ] System generates balanced dataset (equal distribution across 3 categories)
- [ ] K-Means successfully clusters sentences (k=3)
- [ ] System generates test samples
- [ ] All 54 KNN configurations execute without errors
- [ ] Results are accurate and reproducible

### Phase 2: Code Quality ✓
- [ ] All files < 200 lines
- [ ] No Python loops in data processing (100% NumPy vectorization)
- [ ] Type hints on all functions
- [ ] Comprehensive docstrings
- [ ] Error handling for invalid inputs

### Phase 3: Documentation ✓
- [ ] README.md auto-generated with all required sections
- [ ] Methodology explained in non-technical language
- [ ] Results tables are clear and formatted
- [ ] Analysis explains WHY results occurred
- [ ] Examples and visualizations included

### Phase 4: Professional Polish ✓
- [ ] requirements.txt has exact versions
- [ ] .gitignore protects sensitive files
- [ ] Project structure matches specification
- [ ] Code passes 30-second performance benchmark
- [ ] GitHub upload instructions provided

---

## 8. Constraints and Assumptions

### 8.1 Constraints

**Technical Constraints:**
- Must run on WSL (Windows Subsystem for Linux)
- Must use UV virtual environment (not conda, not venv)
- Cannot use external APIs or services (no API keys)
- Must complete execution in < 2 minutes
- Maximum 200 lines per code file

**Data Constraints:**
- Synthetic sentences only (template-based generation)
- 3 categories maximum per domain
- Word2Vec model must be pre-trained (no training from scratch)
- Sentence length: 5-15 words recommended

**Resource Constraints:**
- Assume single CPU core (but optimize with vectorization)
- RAM: < 2GB usage
- Disk: < 50MB total project size

### 8.2 Assumptions

**User Assumptions:**
- User has basic command-line knowledge
- User can run Python scripts
- User has WSL installed (if on Windows)
- User provides valid integer inputs when prompted

**Technical Assumptions:**
- Word2Vec model provides 100-300 dimensional vectors
- Pre-trained model has reasonable vocabulary coverage
- Sentence categories have SOME semantic distinction
- NumPy broadcasting works as expected

**Data Assumptions:**
- Template-based generation produces valid sentences
- Three categories are distinguishable to humans
- Test sentences follow similar patterns as training sentences
- Missing words in Word2Vec can be handled with zero vectors or mean vectors

---

## 9. Security and Input Validation

### 9.1 Input Validation

**User Input Checks:**

```python
# Sentence count [x]
if not isinstance(x, int):
    raise ValueError("Sentence count must be an integer")
if x < 9:
    raise ValueError("Minimum 9 sentences required (3 per category)")
if x > 1000:
    raise ValueError("Maximum 1000 sentences allowed")
if x % 3 != 0:
    x = (x // 3) * 3  # Round down to nearest multiple of 3
    print(f"Adjusted to {x} sentences for equal distribution")

# Domain selection
valid_domains = ['1', '2', '3', '4', '5']
if domain_choice not in valid_domains:
    raise ValueError("Invalid domain selection. Choose 1-5.")

# Sample count [k]
if not isinstance(k, int):
    raise ValueError("Sample count must be an integer")
if k < 3:
    raise ValueError("Minimum 3 test sentences required")
if k > 50:
    raise ValueError("Maximum 50 test sentences allowed")
```

### 9.2 Security Considerations

**No Security Risks (Local Only):**
- No API keys or credentials required
- No external service calls
- No network access needed
- No user authentication

**File System Safety:**
- Write only to project directory
- No system file modifications
- Validate file paths before writing
- Handle write permission errors gracefully

**Data Privacy:**
- All data is synthetic (no PII)
- No user data collection
- No telemetry or logging to external services

---

## 10. Dependencies and Requirements

### 10.1 Python Requirements

**requirements.txt** (exact versions):
```
numpy==1.24.3
gensim==4.3.2
scipy==1.10.1
```

**Alternative (if lightweight mock Word2Vec):**
```
numpy==1.24.3
```

### 10.2 System Requirements

**Operating System:**
- Primary: WSL (Ubuntu 20.04 or later)
- Also supports: Linux, macOS
- Windows (native): Limited support, prefer WSL

**Python:**
- Version: 3.10, 3.11, or 3.12
- Not tested: 3.9 (may work), 3.13+ (未验证)

**Environment Manager:**
- UV: Required (fastest installation)
- Fallback: Standard venv (not recommended)

---

## 11. Future Enhancements (Out of Scope for V1)

**Not Included in Current Version:**
- ❌ 4+ categories
- ❌ Deep learning models (BERT, transformers)
- ❌ Interactive visualizations (plots, graphs)
- ❌ Model persistence (saving/loading trained models)
- ❌ Hyperparameter tuning (grid search)
- ❌ Cross-validation
- ❌ More distance metrics (Cosine, Mahalanobis)
- ❌ More normalization methods (Robust, PowerTransform)
- ❌ Real-world dataset support (CSV upload)
- ❌ GUI interface

**Potential V2 Features:**
- Add visualization of clusters in 2D (t-SNE or PCA)
- Support custom sentence upload
- Compare with scikit-learn implementations
- Add more K-Means initialization strategies

---

## 12. Glossary (for Non-Technical Users)

**Machine Learning Terms:**
- **Supervised Learning**: Teaching the computer using labeled examples (like KNN)
- **Unsupervised Learning**: Computer finds patterns without labels (like K-Means)
- **Vectorization**: Converting text into numbers that computers can process
- **Normalization**: Scaling numbers to a standard range for fair comparison
- **Distance Metric**: A way to measure how "similar" two things are

**Algorithm-Specific:**
- **K-Means**: Groups similar items automatically (like sorting socks by color)
- **KNN (K-Nearest Neighbors)**: Predicts by asking "what are my neighbors?" (like finding similar movies)
- **Word2Vec**: A tool that understands word meanings through context

**Technical Terms:**
- **NumPy**: A Python library for fast math on arrays of numbers
- **UV**: A modern Python package installer (faster than pip)
- **WSL**: Windows Subsystem for Linux (Linux environment on Windows)

---

## Document Approval

**Status:** ✅ Ready for Implementation  
**Next Step:** Proceed to tasks.json and begin Phase 2  
**Estimated Development Time:** 8-12 hours  
**Target Completion:** Within 1 week

---

**End of PRD.md**