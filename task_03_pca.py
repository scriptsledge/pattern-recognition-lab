import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.datasets import load_digits

# Task 3: PCA (Dimensionality Reduction)
print("--- Task 3: PCA Analysis ---")

# Step 1: Load High-Dimensional Data (Digits: 64 features)
digits = load_digits()
X, y = digits.data, digits.target

# Step 2: Apply PCA
pca = PCA(n_components=2)
X_reduced = pca.fit_transform(X)

# Step 3: Compare Shapes & Variance
print(f"Original Shape: {X.shape} (64 features)")
print(f"Reduced Shape:  {X_reduced.shape} (2 features)")
print(f"Explained Variance Ratio: {pca.explained_variance_ratio_}")

# Step 4: Visualize Comparison
plt.figure(figsize=(12, 5), facecolor='white')

# Subplot 1: Original Space (First 2 Features)
plt.subplot(1, 2, 1)
plt.scatter(X[:, 0], X[:, 1], c=y, cmap='plasma', alpha=0.6)
plt.title("Original Space (1st 2 Features)")
plt.xlabel("Feature 0"); plt.ylabel("Feature 1")

# Subplot 2: Reduced Space (PCA)
plt.subplot(1, 2, 2)
plt.scatter(X_reduced[:, 0], X_reduced[:, 1], c=y, cmap='plasma', alpha=0.6)
plt.title("Reduced Space (PCA 2D)")
plt.xlabel("PC 1"); plt.ylabel("PC 2")

plt.tight_layout()
plt.savefig('task_03_output.png')
print("Comparison plot saved as 'task_03_output.png'")
