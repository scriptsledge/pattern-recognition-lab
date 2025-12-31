import numpy as np

# Task 5: Distance Metrics
print("--- Task 5: Distance Calculation ---")

# Step 1: Define Points
p1 = np.array([1, 2, 3])
p2 = np.array([4, 6, 8])

print(f"Point A: {p1}")
print(f"Point B: {p2}")

# Step 2: Euclidean Distance (L2 Norm)
# Formula: sqrt(sum((a - b)^2))
dist_euclidean = np.sqrt(np.sum((p1 - p2) ** 2))

# Step 3: Manhattan Distance (L1 Norm)
# Formula: sum(|a - b|)
dist_manhattan = np.sum(np.abs(p1 - p2))

print(f"Euclidean Distance: {dist_euclidean:.4f}")
print(f"Manhattan Distance: {dist_manhattan:.4f}")
