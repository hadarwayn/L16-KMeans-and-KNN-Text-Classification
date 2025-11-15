# 🎓 K-Means & KNN Text Classification Project

### *A Comprehensive Machine Learning Educational Demonstration*

**Author:** Hadar Wayn | **Year:** 2025

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![NumPy](https://img.shields.io/badge/NumPy-vectorized-green.svg)](https://numpy.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

---

## 📋 Table of Contents

1. [Abstract & Project Overview](#-abstract--project-overview)
2. [Project Goals](#-project-goals)
3. [Target Users & Real-World Applications](#-target-users--real-world-applications)
4. [Solution Methodology](#-solution-methodology)
5. [Functional Requirements](#-functional-requirements)
6. [Technical Requirements](#-technical-requirements)
7. [Constraints, Assumptions & Security](#-constraints-assumptions--security)
8. [Installation & Setup Guide](#-installation--setup-guide)
9. [How to Run](#-how-to-run)
10. [Project Structure & Files](#-project-structure--files)
11. [License](#-license)
12. [Author](#-author)
13. [Acknowledgments](#-acknowledgments)
14. [**Run Results & Analysis**](#-run-results--analysis) ⬅️ *Auto-generated after each run*

---

## 📚 Abstract & Project Overview

This project is an **educational machine learning demonstration** that explores the fundamental differences between:
- **Unsupervised Learning** (K-Means Clustering): Discovering patterns in data without labeled examples
- **Supervised Learning** (K-Nearest Neighbors): Making predictions using labeled training data

### What Makes This Project Special?

🎯 **Comprehensive Analysis**: Runs 54 different classification scenarios to show how algorithm parameters affect outcomes

🔬 **Scientific Rigor**: Uses NumPy vectorization for efficient computation, avoiding slow Python loops

📊 **Auto-Generated Documentation**: Results sections are automatically generated with real data from your runs

🧠 **Deep Learning Insights**: Demonstrates how preprocessing choices (normalization, distance metrics) dramatically impact performance

**Workflow**: Generate synthetic text → Convert to vectors → Apply clustering → Run classification → Analyze results

---

## 🎯 Project Goals

### Primary Goals

| Goal | Description | Learning Outcome |
|------|-------------|------------------|
| **Master Core Algorithms** | Implement K-Means and KNN from scratch using NumPy | Deep understanding of how these algorithms work internally |
| **Understand Preprocessing** | Apply 3 normalization methods and 3 distance metrics | See how preprocessing choices affect model performance |
| **Compare Learning Paradigms** | Contrast unsupervised vs. supervised learning | Understand when to use each approach |
| **Learn Text Vectorization** | Convert text to numerical representations | Foundation for NLP and text mining |
| **Develop ML Intuition** | Experiment with parameters and analyze results | Build intuition for hyperparameter tuning |

### Key Learning Objectives

✅ **Algorithmic Understanding**: Implement ML algorithms without relying on sklearn

✅ **Data Preprocessing**: Master normalization techniques and their impact

✅ **Vector Representations**: Learn how machines "understand" text through Word2Vec

✅ **Performance Evaluation**: Analyze and interpret classification results

✅ **Code Quality**: Write clean, modular, well-documented Python code

---

## 👥 Target Users & Real-World Applications

### Who Is This Project For?

| User Type | Why This Project? | What You'll Gain |
|-----------|-------------------|------------------|
| **AI/ML Students** | Hands-on lab for classification & clustering fundamentals | Practical understanding beyond theory |
| **Data Science Beginners** | Portfolio project demonstrating core ML skills | Proof of text preprocessing expertise |
| **Software Engineers** | Introduction to integrating ML into applications | Foundation for AI-powered features |
| **Career Changers** | Concrete example for interviews and portfolios | Demonstrates coding + ML knowledge |
| **Educators** | Ready-to-use teaching material for ML courses | Interactive demonstration tool |

### The 'So What?' — Real-World Relevance

While this project uses **simulated data** for learning purposes, the algorithms and techniques are the foundation of many real-world AI systems:

#### 🌐 Industry Applications

| Domain | Application | Algorithm Used | Business Impact |
|--------|-------------|----------------|-----------------|
| **E-Commerce** | Product review sentiment analysis | KNN Classification | Improve customer satisfaction |
| **Customer Support** | Ticket categorization (Bug/Feature/Question) | K-Means + KNN | Faster response times |
| **Content Platforms** | News article topic classification | Text Vectorization + KNN | Better content recommendations |
| **Email Services** | Spam/Ham detection | Distance-based classification | Reduce inbox clutter |
| **Social Media** | Content moderation (Toxic/Safe/Neutral) | Supervised classification | Safer online communities |
| **Healthcare** | Patient symptom clustering | K-Means | Identify disease patterns |

**Why It Matters**: Understanding these foundational algorithms is essential for building, debugging, and improving AI systems in production.

---

## 🚀 Solution Methodology

The project follows a systematic 5-step pipeline:

### Step 1: Text to Vectors (Word2Vec)

**What**: Converting words into numerical vectors

**How**: Each word is represented as a multi-dimensional vector using a pre-trained Word2Vec model. A sentence vector is the average of all word vectors.

**Why**: Machine learning algorithms require numerical input. Word2Vec captures semantic meaning (e.g., "happy" and "joyful" have similar vectors).

### Step 2: Normalization Methods

We test 3 normalization techniques to see which works best:

| Method | Formula | When to Use | Pros & Cons |
|--------|---------|-------------|-------------|
| **Z-Score** | `(X - mean) / std` | Data has outliers and normal distribution | ✅ Handles outliers<br>❌ Sensitive to extreme values |
| **Min-Max** | `(X - min) / (max - min)` | Need values in [0,1] range | ✅ Simple, interpretable<br>❌ Sensitive to outliers |
| **IQR** | `(X - Q1) / (Q3 - Q1)` | Heavy outliers present | ✅ Robust to outliers<br>❌ Less intuitive |

### Step 3: Distance Metrics

We measure "similarity" between vectors using 3 different distance metrics:

| Metric | Formula | Analogy | Best For |
|--------|---------|---------|----------|
| **Euclidean** (L2) | `√Σ(xi - yi)²` | "As the crow flies" straight-line distance | General-purpose, balanced data |
| **Manhattan** (L1) | `Σ|xi - yi|` | "City block" walking distance | High-dimensional data, outliers |
| **Chebyshev** (L∞) | `max(|xi - yi|)` | "Chess king move" maximum difference | When one feature dominates |

### Step 4: K-Means Clustering (Unsupervised)

**Goal**: Group sentences into 3 clusters **without using labels**

**Algorithm**:
1. Initialize 3 random cluster centers (centroids)
2. Assign each sentence to nearest centroid
3. Recalculate centroids as mean of assigned sentences
4. Repeat steps 2-3 until convergence

**Key Insight**: K-Means discovers patterns automatically, but the clusters may not match human-defined categories.

### Step 5: KNN Classification (Supervised)

**Goal**: Predict category labels using labeled training data

**Algorithm**:
1. For each test sentence, find K nearest training sentences (using distance metric)
2. Look at the labels of those K neighbors
3. Predict the most common label (majority vote)

**Configuration Matrix**: We test 18 combinations (3 norms × 3 distances × 2 K-values) with both true labels AND K-Means labels = **54 total runs**

---

## 🛠️ Functional Requirements

✅ Generate synthetic dataset with user-defined size and domain (5 domains available)

✅ Vectorize text using pre-trained Word2Vec model (Gensim) or mock vectorizer

✅ Perform K-Means clustering and evaluate against true labels

✅ Execute matrix of 54 different KNN classification scenarios

✅ Automatically generate results sections with comprehensive analysis

---

## 🔧 Technical Requirements

### Technology Stack

| Requirement | Specification | Status |
|-------------|---------------|--------|
| **Python Version** | 3.10+ | ✅ |
| **Environment Manager** | UV (for fast dependency installation) | ✅ |
| **Primary Library** | NumPy (all operations vectorized) | ✅ |
| **Text Embeddings** | Gensim Word2Vec or Mock Vectorizer | ✅ |
| **Code Style** | Modular, <200 lines per file | ✅ |
| **Performance** | Complete run in <2 minutes | ✅ |

### Architecture Principles

🔹 **Vectorization First**: No Python loops for array operations (uses NumPy broadcasting)

🔹 **Modular Design**: Each file has single responsibility

🔹 **Type Hints**: All functions include parameter and return types

🔹 **Documentation**: Comprehensive docstrings and comments

🔹 **No External APIs**: Fully local processing, no API keys required

---

## ⚠️ Constraints, Assumptions & Security

### Constraints

- **Local Execution Only**: No cloud services or external APIs (except optional Word2Vec download)
- **Synthetic Data**: Uses template-generated sentences, not real-world text
- **Fixed Categories**: Limited to 3 categories per domain
- **Resource Limits**: Designed for datasets up to 1,000 training sentences

### Assumptions

- User has basic command-line familiarity
- Word2Vec model (if used) has adequate vocabulary coverage for the domain
- Categories are semantically distinct (not guaranteed for K-Means)
- Python environment is properly configured

### Security Considerations

✅ **Safe for Local Use**:
- No user data collection or telemetry
- No network requests after initial model download (optional)
- All processing happens locally on your machine
- No API keys or credentials required

✅ **Code Safety**:
- Input validation prevents invalid values
- No code execution from user input
- `.gitignore` configured to prevent committing secrets

---

## 💻 Installation & Setup Guide

### Prerequisites

- Python 3.10 or higher
- Internet connection (optional, for Word2Vec model download)
- ~500MB free disk space (if using pre-trained model)

### Step-by-Step Installation

#### 1. Install UV (Modern Python Package Manager)

```bash
# On Linux/macOS (WSL)
curl -LsSf https://astral.sh/uv/install.sh | sh

# Verify installation
uv --version
```

#### 2. Clone the Repository

```bash
git clone https://github.com/yourusername/L16-kmeans-knn.git
cd L16-kmeans-knn
```

#### 3. Create Virtual Environment

```bash
# Create environment
uv venv

# Activate environment
source .venv/bin/activate  # Linux/macOS/WSL
# or
.venv\Scripts\activate   # Windows PowerShell
```

#### 4. Install Dependencies

```bash
uv pip install -r requirements.txt
```

**Note**: First run will download the Word2Vec model (~100MB) if Gensim is available. Otherwise, a lightweight mock vectorizer will be used.

---

## 🚀 How to Run

### Basic Usage

```bash
python main.py
```

### Interactive Prompts

You'll be asked to provide:

1. **Training sentence count** (e.g., 30) - Must be divisible by 3
2. **Test sentence count** (e.g., 10)
3. **Domain selection** (1-5):
   - 1: Sentiment (Positive/Negative/Neutral)
   - 2: Emotions (Happy/Sad/Angry)
   - 3: Categories (Animals/Vehicles/Technology)
   - 4: Weather (Sunny/Rainy/Snowy)
   - 5: Activities (Sports/Reading/Cooking)

### Output

After completion, you'll find:

- **README.md** - This file, with new results section appended
- **run_history.json** - Stores last 2 runs for comparison
- Console output with progress updates and execution time

### Running Multiple Times

- Each run generates a new results section
- The **last 2 runs** are displayed in the README for comparison
- Older runs are stored in `run_history.json`

---

## 📂 Project Structure & Files

```
L16/
├── main.py                  # Entry point - orchestrates entire workflow
├── requirements.txt         # Python dependencies with versions
├── .gitignore              # Git ignore rules (venv, cache, etc.)
├── README.md               # This documentation (static + dynamic results)
├── LICENSE                 # MIT License
│
├── src/                    # Source code modules
│   ├── data_generator.py   # User input & sentence generation
│   ├── vectorizer.py       # Word2Vec text-to-vector conversion
│   ├── ml_models.py        # K-Means & KNN implementations
│   ├── runner.py           # KNN evaluation matrix executor
│   ├── results_generator.py # Results section generation logic
│   │
│   └── utils/              # Utility modules
│       ├── __init__.py     # Package initializer
│       ├── normalization.py  # Z-Score, Min-Max, IQR normalization
│       ├── metrics.py        # Euclidean, Manhattan, Chebyshev distances
│       └── analysis.py       # Result analysis & confusion matrix
│
└── docs/                   # Documentation
    ├── prd.md             # Product Requirements Document
    └── tasks.json         # Implementation task breakdown
```

### File Responsibilities

| File | Lines | Purpose | Key Functions |
|------|-------|---------|---------------|
| `main.py` | <100 | Orchestration & user interaction | `main()` |
| `data_generator.py` | <200 | Sentence generation & validation | `generate_training_dataset()`, `generate_test_samples()` |
| `vectorizer.py` | <150 | Word2Vec integration | `vectorize_sentences()` |
| `ml_models.py` | <180 | K-Means & KNN algorithms | `kmeans_cluster()`, `knn_classify()` |
| `normalization.py` | <120 | Data preprocessing | `z_score_normalize()`, `min_max_normalize()` |
| `metrics.py` | <100 | Distance calculations | `euclidean_distance()`, `manhattan_distance()` |
| `results_generator.py` | <200 | Generate results sections | `generate_results_section()` |

---

## 📜 License

This project is licensed under the **MIT License**.

```
MIT License

Copyright (c) 2025 Hadar Wayn

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.
```

---

## ✍️ Author

**Hadar Wayn**

- 📧 Email: [Your Email]
- 💼 GitHub: [Your GitHub Profile]
- 🔗 LinkedIn: [Your LinkedIn Profile]

Feel free to reach out for:
- Questions about the project
- Collaboration opportunities
- Bug reports or feature requests
- Educational use cases

---

## 🙏 Acknowledgments

This project wouldn't be possible without these amazing open-source tools:

### Core Dependencies

- **[NumPy](https://numpy.org/)** - The fundamental package for scientific computing in Python
- **[Gensim](https://radimrehurek.com/gensim/)** - Topic modeling and Word2Vec implementations
- **[Python](https://www.python.org/)** - The programming language that powers this project

### Development Tools

- **[UV](https://github.com/astral-sh/uv)** by Astral - Lightning-fast Python package installer
- **[Git](https://git-scm.com/)** - Version control system
- **[GitHub](https://github.com/)** - Code hosting and collaboration

### Learning Resources

- Stanford CS229: Machine Learning course materials
- "Introduction to Statistical Learning" by James, Witten, Hastie, Tibshirani
- scikit-learn documentation for algorithm intuition

---

## 📊 Run Results & Analysis

**This section is auto-generated after each run. The last 2 runs are displayed below for comparison.**

---


### 🔬 Run #3 - November 15, 2025 at 19:43

#### Configuration

- **Domain**: Emotions (Happy/Sad/Angry)
- **Training Sentences**: 48
- **Test Sentences**: 10
- **Vector Dimensions**: 100D
- **Execution Time**: 17.99 seconds

#### 📊 Dataset Sample

| Category | Training Examples |
|----------|-------------------|
| **Angry** | "I am furious and enraged"<br>"Hostility fills the air" |
| **Happy** | "I cherish this happiness"<br>"Happiness surrounds me now" |
| **Sad** | "Loneliness makes me tearful"<br>"This brings me deep sorrow" |

#### ✅ K-Means Clustering Results

- **Clustering Accuracy**: **43.8%** (21/48 correct)

**Confusion Matrix:**

| True \ Predicted |Angry | Happy | Sad |
|---|---|---|---|
| **Angry** |0 | 6 | 10 |
| **Happy** |0 | 10 | 6 |
| **Sad** |0 | 5 | 11 |

**Sample Misclassifications:**

- "Happiness surrounds me now" → True: **Happy**, Predicted: **Sad**
- "I am furious and enraged" → True: **Angry**, Predicted: **Happy**
- "Hostility fills the air" → True: **Angry**, Predicted: **Sad**

#### 🎯 KNN Classification Results

**Sample Predictions** (first 5 test sentences):

| Test Sentence | Expected | Best Config | Worst Config |
|:--------------|:---------|:------------|:-------------|
| "I am smiling and laughing" | **Happy** | Angry | Angry |
| "This brings me deep sorrow" | **Sad** | Sad | Angry |
| "I feel irritated right now" | **Angry** | Angry | Angry |
| "I am smiling and laughing" | **Happy** | Angry | Angry |
| "I mourn this moment" | **Sad** | Angry | Happy |

#### 📈 Performance Analysis

**Best vs. Worst Configuration:**

| Metric | Best | Worst | Difference |
|--------|------|-------|------------|
| **Configuration** | `iqr-chebyshev-k3` | `iqr-chebyshev-k5` | — |
| **Accuracy** | **40.0%** | 20.0% | 20.0pp |
| **Normalization** | iqr | iqr | — |
| **Distance** | chebyshev | chebyshev | — |
| **K Value** | 3 | 5 | — |

**Performance by Method:**

| Normalization | Avg Accuracy | Best | Worst |
|---------------|--------------|------|-------|
| **zscore** | 21.7% | 30.0% | 20.0% |
| **minmax** | 21.7% | 30.0% | 20.0% |
| **iqr** | 23.3% | 40.0% | 20.0% |

| Distance Metric | Avg Accuracy | Best | Worst |
|-----------------|--------------|------|-------|
| **euclidean** | 20.0% | 20.0% | 20.0% |
| **manhattan** | 20.0% | 20.0% | 20.0% |
| **chebyshev** | 26.7% | 40.0% | 20.0% |

| K Value | Avg Accuracy | Interpretation |
|---------|--------------|----------------|
| **k=3** | 24.4% | More sensitive to local patterns |
| **k=5** | 20.0% | Smoother, more stable predictions |

**Top 10 Configurations:**

| Rank | Configuration | Accuracy |
|------|---------------|----------|
| 1 | `iqr-chebyshev-k3` | **40.0%** |
| 2 | `zscore-chebyshev-k3` | **30.0%** |
| 3 | `minmax-chebyshev-k3` | **30.0%** |
| 4 | `zscore-euclidean-k3` | **20.0%** |
| 5 | `zscore-euclidean-k5` | **20.0%** |
| 6 | `zscore-manhattan-k3` | **20.0%** |
| 7 | `zscore-manhattan-k5` | **20.0%** |
| 8 | `zscore-chebyshev-k5` | **20.0%** |
| 9 | `minmax-euclidean-k3` | **20.0%** |
| 10 | `minmax-euclidean-k5` | **20.0%** |

#### 💡 Key Insights

1. **K-Means Performance**: Achieved 43.8% accuracy without using labels
2. **Best KNN Config**: `iqr-chebyshev-k3` achieved 40.0% accuracy
3. **Worst KNN Config**: `iqr-chebyshev-k5` achieved 20.0% accuracy
4. **Performance Spread**: 20.0 percentage point difference between best and worst
5. **Best Normalization**: **iqr** (avg: 23.3%)
6. **Best Distance Metric**: **chebyshev** (avg: 26.7%)

---


### 🔬 Run #4 - November 15, 2025 at 19:44

#### Configuration

- **Domain**: Categories (Animals/Vehicles/Technology)
- **Training Sentences**: 99
- **Test Sentences**: 10
- **Vector Dimensions**: 100D
- **Execution Time**: 15.27 seconds

#### 📊 Dataset Sample

| Category | Training Examples |
|----------|-------------------|
| **Animals** | "The elephant has a long trunk"<br>"The monkey climbs the tree" |
| **Technology** | "The computer processes data quickly"<br>"A smartphone displays bright screens" |
| **Vehicles** | "A bus transports many passengers"<br>"A bicycle rides through parks" |

#### ✅ K-Means Clustering Results

- **Clustering Accuracy**: **51.5%** (51/99 correct)

**Confusion Matrix:**

| True \ Predicted |Animals | Technology | Vehicles |
|---|---|---|---|
| **Animals** |30 | 0 | 3 |
| **Technology** |16 | 0 | 17 |
| **Vehicles** |12 | 0 | 21 |

**Sample Misclassifications:**

- "The computer processes data quickly" → True: **Technology**, Predicted: **Animals**
- "A smartphone displays bright screens" → True: **Technology**, Predicted: **Vehicles**
- "The server handles multiple requests" → True: **Technology**, Predicted: **Animals**

#### 🎯 KNN Classification Results

**Sample Predictions** (first 5 test sentences):

| Test Sentence | Expected | Best Config | Worst Config |
|:--------------|:---------|:------------|:-------------|
| "A bear catches fresh fish" | **Animals** | Technology | Technology |
| "The airplane flies above clouds" | **Vehicles** | Vehicles | Vehicles |
| "Robots perform complex tasks" | **Technology** | Technology | Technology |
| "A horse gallops across fields" | **Animals** | Technology | Technology |
| "A bus transports many passengers" | **Vehicles** | Technology | Technology |

#### 📈 Performance Analysis

**Best vs. Worst Configuration:**

| Metric | Best | Worst | Difference |
|--------|------|-------|------------|
| **Configuration** | `zscore-euclidean-k3` | `iqr-chebyshev-k5` | — |
| **Accuracy** | **60.0%** | 60.0% | 0.0pp |
| **Normalization** | zscore | iqr | — |
| **Distance** | euclidean | chebyshev | — |
| **K Value** | 3 | 5 | — |

**Performance by Method:**

| Normalization | Avg Accuracy | Best | Worst |
|---------------|--------------|------|-------|
| **zscore** | 60.0% | 60.0% | 60.0% |
| **minmax** | 60.0% | 60.0% | 60.0% |
| **iqr** | 60.0% | 60.0% | 60.0% |

| Distance Metric | Avg Accuracy | Best | Worst |
|-----------------|--------------|------|-------|
| **euclidean** | 60.0% | 60.0% | 60.0% |
| **manhattan** | 60.0% | 60.0% | 60.0% |
| **chebyshev** | 60.0% | 60.0% | 60.0% |

| K Value | Avg Accuracy | Interpretation |
|---------|--------------|----------------|
| **k=3** | 60.0% | More sensitive to local patterns |
| **k=5** | 60.0% | Smoother, more stable predictions |

**Top 10 Configurations:**

| Rank | Configuration | Accuracy |
|------|---------------|----------|
| 1 | `zscore-euclidean-k3` | **60.0%** |
| 2 | `zscore-euclidean-k5` | **60.0%** |
| 3 | `zscore-manhattan-k3` | **60.0%** |
| 4 | `zscore-manhattan-k5` | **60.0%** |
| 5 | `zscore-chebyshev-k3` | **60.0%** |
| 6 | `zscore-chebyshev-k5` | **60.0%** |
| 7 | `minmax-euclidean-k3` | **60.0%** |
| 8 | `minmax-euclidean-k5` | **60.0%** |
| 9 | `minmax-manhattan-k3` | **60.0%** |
| 10 | `minmax-manhattan-k5` | **60.0%** |

#### 💡 Key Insights

1. **K-Means Performance**: Achieved 51.5% accuracy without using labels
2. **Best KNN Config**: `zscore-euclidean-k3` achieved 60.0% accuracy
3. **Worst KNN Config**: `iqr-chebyshev-k5` achieved 60.0% accuracy
4. **Performance Spread**: 0.0 percentage point difference between best and worst
5. **Best Normalization**: **zscore** (avg: 60.0%)
6. **Best Distance Metric**: **euclidean** (avg: 60.0%)

---
