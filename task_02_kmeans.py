import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.datasets import make_blobs

# Task 2: K-Means Clustering
print("--- Task 2: K-Means Clustering ---")

# Step 1: Generate Synthetic Data
X, _ = make_blobs(n_samples=300, centers=3, cluster_std=0.60, random_state=0)

# Step 2: Apply K-Means
k_clusters = 3
kmeans = KMeans(n_clusters=k_clusters, n_init='auto')
kmeans.fit(X)
labels = kmeans.predict(X)
centers = kmeans.cluster_centers_

# Step 3: Visualize
plt.figure(facecolor='#eff1f5')
plt.scatter(X[:, 0], X[:, 1], c=labels, cmap='cool', label='Points')
plt.scatter(centers[:, 0], centers[:, 1], c='#d20f39', s=200, marker='X', label='Centroids')
plt.title(f"K-Means (K={k_clusters})")
plt.legend()
plt.savefig('task_02_output.png')

print(f"Cluster Centroids found:\n{centers}")
print("Plot saved as 'task_02_output.png'")
