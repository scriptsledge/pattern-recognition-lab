from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier

# Task 1: KNN Classifier on Wine Dataset
# Step 1: Load Data
data = load_wine()
X, y = data.data, data.target

# Step 2: Split Data (70% Train, 30% Test)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# Step 3: Train KNN Classifier
k_val = 5
model = KNeighborsClassifier(n_neighbors=k_val)
model.fit(X_train, y_train)

# Step 4: Evaluate
acc = model.score(X_test, y_test)

print("--- Task 1: KNN Results ---")
print(f"Dataset: Wine (Classes: {len(data.target_names)})")
print(f"Training Samples: {len(X_train)}, Test Samples: {len(X_test)}")
print(f"Neighbor Count (K): {k_val}")
print(f"Model Accuracy: {acc:.2%}")
