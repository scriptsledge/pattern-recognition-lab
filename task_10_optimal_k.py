import matplotlib.pyplot as plt
from sklearn.datasets import load_digits
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split

# Task 10: Optimal K Search
print("--- Task 10: Hyperparameter Tuning (K) ---")

# Step 1: Prepare Data
digits = load_digits()
X_train, X_test, y_train, y_test = train_test_split(digits.data, digits.target, test_size=0.25, random_state=42)

# Step 2: Iterate K from 1 to 20
k_values = range(1, 21)
accuracies = []

for k in k_values:
    model = KNeighborsClassifier(n_neighbors=k)
    model.fit(X_train, y_train)
    acc = model.score(X_test, y_test)
    accuracies.append(acc)

# Step 3: Find Optimal
best_k = k_values[accuracies.index(max(accuracies))]
print(f"Optimal K found: {best_k} (Accuracy: {max(accuracies):.2%})")

# Step 4: Plot
plt.figure(facecolor='#eff1f5')
plt.plot(k_values, accuracies, marker='o', color='#1e66f5', linewidth=2)
plt.title(f"KNN Accuracy vs K (Best: K={best_k})")
plt.xlabel("K Neighbors"); plt.ylabel("Accuracy")
plt.grid(True)
plt.savefig('task_10_output.png')
print("Graph saved as 'task_10_output.png'")
