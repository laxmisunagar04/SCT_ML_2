# mall_kmeans.py

import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
import seaborn as sns

# Step 1: Load dataset
data = pd.read_csv("Mall_Customers.csv")

# Step 2: Explore
print("First 5 rows:\n", data.head())
print("\nInfo:\n"); print(data.info())
print("\nDescription:\n", data.describe())

# Step 3: Select features
X = data[["Annual Income (k$)", "Spending Score (1-100)"]]

# Step 4: Elbow method
wcss = []
for i in range(1, 11):
    kmeans = KMeans(n_clusters=i, init="k-means++", random_state=42)
    kmeans.fit(X)
    wcss.append(kmeans.inertia_)

plt.figure(figsize=(8,5))
plt.plot(range(1, 11), wcss, marker="o")
plt.title("Elbow Method")
plt.xlabel("Clusters")
plt.ylabel("WCSS")
plt.show()

# Step 5: Apply KMeans (choose k=5 as example)
kmeans = KMeans(n_clusters=5, init="k-means++", random_state=42)
y_kmeans = kmeans.fit_predict(X)

# Step 6: Visualize clusters
plt.figure(figsize=(10,6))
sns.scatterplot(x=X["Annual Income (k$)"], y=X["Spending Score (1-100)"],
                hue=y_kmeans, palette="Set1", s=100, alpha=0.7, edgecolor="k")

# Plot centroids
centers = kmeans.cluster_centers_
plt.scatter(centers[:,0], centers[:,1], c="black", s=300, marker="X", label="Centroids")
plt.title("Customer Segments - KMeans")
plt.xlabel("Annual Income (k$)")
plt.ylabel("Spending Score (1-100)")
plt.legend()
plt.show()


