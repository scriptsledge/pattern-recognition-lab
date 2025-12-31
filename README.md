# Pattern Recognition Lab II

![License](https://img.shields.io/badge/License-MIT-fab387?style=for-the-badge&logo=opensourceinitiative&logoColor=1e1e2e)
![Python](https://img.shields.io/badge/Python-3.12-89b4fa?style=for-the-badge&logo=python&logoColor=1e1e2e)
![Status](https://img.shields.io/badge/Status-Completed-a6e3a1?style=for-the-badge)
![Theme](https://img.shields.io/badge/Theme-Catppuccin_Mocha-cba6f7?style=for-the-badge&logo=palette&logoColor=1e1e2e)

## 📌 Overview

This repository contains the implementation of ten advanced Pattern Recognition algorithms and techniques. Each module is architected to demonstrate core machine learning principles, ranging from supervised classification and dimensionality reduction to clustering and noise sensitivity analysis. The implementations prioritize algorithmic clarity, vectorization via NumPy, and visualization of decision boundaries and feature spaces.

**Technical Stack:**
- **Language:** Python 3.12+
- **Core Libraries:** `scikit-learn`, `numpy`, `matplotlib`, `scipy`
- **Environment Management:** `uv`

---

## 📂 Laboratory Experiments

| ID | Task Description | Key Concepts | Source Code |
| :--- | :--- | :--- | :---: |
| **01** | **K-Nearest Neighbors (KNN)** | Non-parametric classification, Euclidean distance, Wine Dataset | [View](task_01_knn.py) |
| **02** | **K-Means Clustering** | Unsupervised learning, Centroid convergence, Voronoi tessellation | [View](task_02_kmeans.py) |
| **03** | **Principal Component Analysis (PCA)** | Eigenvalue decomposition, Dimensionality reduction, Variance maximization | [View](task_03_pca.py) |
| **04** | **Performance Metrics** | Confusion Matrix, F1-Score, Precision-Recall trade-off | [View](task_04_metrics.py) |
| **05** | **Distance Metrics** | $L_1$ (Manhattan) vs $L_2$ (Euclidean) Norms | [View](task_05_distances.py) |
| **06** | **Naive Bayes Classifier** | Probabilistic modeling, Bayes' Theorem, Gaussian likelihood | [View](task_06_naive_bayes.py) |
| **07** | **Decision Tree Classification** | Information Gain, Gini Impurity, Tree pruning | [View](task_07_decision_tree.py) |
| **08** | **Feature Extraction** | Image processing, Statistical moments (Mean, Variance) | [View](task_08_image_features.py) |
| **09** | **Noise Sensitivity Analysis** | Gaussian noise injection, Signal-to-Noise Ratio (SNR), Robustness | [View](task_09_noise_impact.py) |
| **10** | **Hyperparameter Optimization** | Elbow method, Model complexity, Overfitting vs Underfitting | [View](task_10_optimal_k.py) |

---

## 🔬 Detailed Technical Analysis

### 02. Unsupervised Clustering: K-Means
**Objective:** Partition a dataset into $K$ distinct, non-overlapping subgroups (clusters).
**Algorithm:** The algorithm iteratively minimizes the within-cluster sum of squares (WCSS).
$$ J = \sum_{i=1}^{k} \sum_{x \in S_i} ||x - \mu_i||^2 $$
**Visualization:** The plot below demonstrates the convergence of centroids (marked with 'X') on synthetic blob data.

![K-Means Output](task_02_output.png)

### 03. Dimensionality Reduction: PCA
**Objective:** Project high-dimensional data (64D) into a lower-dimensional space (2D) while preserving maximum variance.
**Technique:** Eigen-decomposition of the covariance matrix.
**Insight:** The projection reveals inherent separability of digit classes even without supervision.

![PCA Output](task_03_output.png)

### 07. Decision Boundary Visualization: Decision Trees
**Objective:** Construct a flowchart-like structure for classification.
**Metric:** Gini Impurity is used to determine the best split at each node.
$$ G = 1 - \sum_{i=1}^{C} p_i^2 $$
**Structure:** A depth-limited tree (Depth=3) prevents overfitting and ensures interpretability.

![Decision Tree](task_07_output.png)

### 10. Model Selection: Optimal K in KNN
**Objective:** Determine the hyperparameter $K$ that balances bias and variance.
**Analysis:**
- **Low K:** High Variance (Overfitting), captures noise.
- **High K:** High Bias (Underfitting), smooths decision boundaries excessively.
- **Optimal:** $K=6$ yields peak accuracy for the Digits dataset.

![Optimal K](task_10_output.png)

---

## ⚙️ Execution Instructions

Ensure you have the `uv` package manager installed.

```bash
# 1. Clone the repository
git clone https://github.com/your-username/patternRecognitionLabII.git
cd patternRecognitionLabII

# 2. Run specific tasks
uv run python task_01_knn.py

# 3. Run all tasks sequentially
for script in task_*.py; do uv run python "$script"; done
```

---

<div align="center">
  <sub>Implemented by Pyzard • 2025</sub>
</div>
