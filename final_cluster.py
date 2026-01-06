import pandas as pd
import numpy as np
import random


df = pd.read_csv('cleaned_sfpd_2018.csv')
coords = df[['X', 'Y']].dropna().values

# Manual KMeans implementation
def manual_kmeans(K, coords, max_iter=100):
    # Random initialization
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


optimal_k = 2
print(f"⏳ Clustering full data with K={optimal_k}...")
labels = manual_kmeans(optimal_k, coords)
print("✅ Clustering complete.")

# Add cluster labels to original dataframe
df = df.dropna(subset=['X', 'Y']).copy()
df['Cluster'] = labels

# Save to CSV
df.to_csv('clustered_sfpd_2018.csv', index=False)
print("💾 Saved as 'clustered_sfpd_2018.csv'")
