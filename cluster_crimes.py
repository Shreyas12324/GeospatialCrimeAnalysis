import pandas as pd
import numpy as np
import random
from sklearn.metrics import silhouette_score
import matplotlib.pyplot as plt

# Load and sample data
df = pd.read_csv('cleaned_sfpd_2018.csv')
df_sampled = df[['X', 'Y']].dropna().sample(n=5000, random_state=42).reset_index(drop=True)
coords = df_sampled[['X', 'Y']].values

# Manual KMeans clustering
def manual_kmeans(K, coords, max_iter=100):
    centroids = coords[random.sample(range(len(coords)), K)]
    
    for _ in range(max_iter):
        labels = np.array([
            np.argmin([np.linalg.norm(point - centroid) for centroid in centroids])
            for point in coords
        ])
        new_centroids = np.array([
            coords[labels == k].mean(axis=0) if len(coords[labels == k]) > 0 else centroids[k]
            for k in range(K)
        ])
        if np.allclose(centroids, new_centroids):
            break
        centroids = new_centroids
    return labels

# Try K from 2 to 6
scores = []
k_values = range(2, 7)

for k in k_values:
    print(f"⏳ Calculating for K={k}...")
    labels = manual_kmeans(k, coords)
    score = silhouette_score(coords, labels)
    scores.append(score)
    print(f"✅ K={k} → Silhouette Score = {score:.4f}")

# Plotting
plt.figure(figsize=(8, 6))
plt.plot(k_values, scores, marker='o')
plt.title('Silhouette Score (Manual, 5000 samples) vs K')
plt.xlabel('K (Number of Clusters)')
plt.ylabel('Silhouette Score')
plt.grid(True)
plt.show()

# Show best K
optimal_k = k_values[np.argmax(scores)]
print(f"\n🏆 Best K based on Silhouette Score: {optimal_k}")
