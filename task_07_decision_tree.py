from sklearn.datasets import load_wine
from sklearn.tree import DecisionTreeClassifier, plot_tree
import matplotlib.pyplot as plt

# Task 7: Decision Tree
print("--- Task 7: Decision Tree Visualization ---")

# Step 1: Load Data
data = load_wine()
X, y = data.data, data.target

# Step 2: Train Tree (Limited Depth for readability)
clf = DecisionTreeClassifier(max_depth=3, random_state=42)
clf.fit(X, y)

# Step 3: Visualize
plt.figure(figsize=(12, 6), facecolor='#eff1f5')
plot_tree(clf, feature_names=data.feature_names, class_names=data.target_names, 
          filled=True, fontsize=9, rounded=True)
plt.title("Decision Tree (Depth=3) on Wine Dataset")
plt.savefig('task_07_output.png')

print("Model trained on Wine dataset.")
print("Decision Graph saved as 'task_07_output.png'.")
