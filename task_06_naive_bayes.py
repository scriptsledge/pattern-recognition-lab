from sklearn.datasets import load_wine
from sklearn.naive_bayes import GaussianNB
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

# Task 6: Naive Bayes Classifier
print("--- Task 6: Naive Bayes ---")

# Step 1: Load & Split
data = load_wine()
X_train, X_test, y_train, y_test = train_test_split(data.data, data.target, test_size=0.3, random_state=42)

# Step 2: Train Gaussian Naive Bayes
gnb = GaussianNB()
gnb.fit(X_train, y_train)

# Step 3: Evaluate
y_pred = gnb.predict(X_test)
acc = gnb.score(X_test, y_test)

print(f"Dataset: Wine")
print(f"Model Accuracy: {acc:.2%}")
print("\nClass-wise Report:")
print(classification_report(y_test, y_pred, target_names=data.target_names))
