###
## Cluster analysis with scikit-learn
###

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.cluster import KMeans

# Load data from CSV file
X_df = pd.read_csv('pca_data.csv')
print(X_df.head())

# Convert to NumPy array
X = X_df.values

## K-means clustering with 2 clusters
kmeans = KMeans(n_clusters=2, random_state=42)
kmeans.fit(X)

# Get cluster labels
labels = kmeans.labels_

# Scatter plot of clustered data
# Colours are simply cl1: black, cl2: red, cl3: green, cl4: blue
plt.figure(figsize=(6,5))
for cl in np.unique(labels):
    plt.scatter(X[labels==cl, 0], X[labels==cl, 1], 
                alpha=0.7, s=14, label=f'Cluster {cl+1}')
plt.xlabel('PC1')
plt.ylabel('PC2')
plt.title('K-means Clustering (k=2)')
plt.show()

## K-means clustering with 3 clusters
kmeans = KMeans(n_clusters=3, random_state=42)
kmeans.fit(X)

# Get cluster labels
labels = kmeans.labels_

# Scatter plot of clustered data
# Colours are simply cl1: black, cl2: red, cl3: green, cl4: blue
plt.figure(figsize=(6,5))
for cl in np.unique(labels):
    plt.scatter(X[labels==cl, 0], X[labels==cl, 1], 
                alpha=0.7, s=14, label=f'Cluster {cl+1}')
plt.xlabel('PC1')
plt.ylabel('PC2')
plt.title('K-means Clustering (k=3)')
plt.show()

## K-means clustering with 4 clusters
kmeans = KMeans(n_clusters=4, random_state=42)
kmeans.fit(X)

# Get cluster labels
labels = kmeans.labels_

# Scatter plot of clustered data
# Colours are simply cl1: black, cl2: red, cl3: green, cl4: blue
plt.figure(figsize=(6,5))
for cl in np.unique(labels):
    plt.scatter(X[labels==cl, 0], X[labels==cl, 1], 
                alpha=0.7, s=14, label=f'Cluster {cl+1}')
plt.xlabel('PC1')
plt.ylabel('PC2')
plt.title('K-means Clustering (k=4)')
plt.show()
