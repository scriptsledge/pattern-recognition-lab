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

# Step 4: Visualize
plt.figure(facecolor='#eff1f5')
plt.scatter(X_reduced[:, 0], X_reduced[:, 1], c=y, cmap='plasma', alpha=0.6)
plt.colorbar(label='Digit Class')
plt.title("PCA: Digits Projected to 2D")
plt.xlabel("PC 1"); plt.ylabel("PC 2")
plt.savefig('task_03_output.png')
print("Visualization saved as 'task_03_output.png'")
