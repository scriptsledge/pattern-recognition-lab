import numpy as np
from sklearn.datasets import load_wine
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split

# Task 9: Noise Impact Analysis
print("--- Task 9: Robustness to Noise ---")

# Step 1: Baseline Performance
X, y = load_wine(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=42)

base_model = KNeighborsClassifier(n_neighbors=3)
base_model.fit(X_train, y_train)
base_acc = base_model.score(X_test, y_test)
print(f"Baseline Accuracy (0% Noise): {base_acc:.2%}")

# Step 2: Add Noise & Evaluate
noise_levels = [0.05, 0.10, 0.20] # 5%, 10%, 20%

for level in noise_levels:
    # Add Gaussian noise proportional to feature std dev
    noise = np.random.normal(0, level, X_test.shape) * np.std(X_test, axis=0)
    X_test_noisy = X_test + noise
    
    acc = base_model.score(X_test_noisy, y_test)
    drop = base_acc - acc
    print(f"Noise: {level:.0%} -> Accuracy: {acc:.2%} (Drop: {drop:.2%})")

print("\nJustification: Noise increases feature variance, causing data points")
print("to cross decision boundaries, reducing separability and accuracy.")
