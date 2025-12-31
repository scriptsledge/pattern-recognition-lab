import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_digits

# Task 8: Feature Extraction
print("--- Task 8: Feature Extraction ---")

# Step 1: Load Image Data
digits = load_digits()
images = digits.images  # 8x8 images
labels = digits.target

# Step 2: Define Feature Extractor
def extract_features(img):
    # Feature 1: Average Intensity (Brightness)
    mean_val = np.mean(img)
    # Feature 2: Variance (Contrast/Spread)
    var_val = np.var(img)
    return [mean_val, var_val]

# Step 3: Extract for first 5 samples
print(f"Processing first 5 images (Size: {images[0].shape})...")
print(f"{'Digit':<5} | {'Mean':<10} | {'Variance':<10}")
print("-" * 30)

for i in range(5):
    feats = extract_features(images[i])
    print(f"{labels[i]:<5} | {feats[0]:<10.4f} | {feats[1]:<10.4f}")
