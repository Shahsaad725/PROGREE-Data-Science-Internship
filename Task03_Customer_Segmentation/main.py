import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt

data = pd.read_csv("mall_customers.csv")

print(data.head())

print("\nData Shape: ", data.shape)

print("\nColumn Names: ", data.columns)

print("\nDataset Information: ")
data.info()

print("\nStatistical Summary: ", data.describe())

print("\nMissing Values: \n",data.isnull().sum())

print("\nData Types: \n",data.dtypes)

print("\nUnique Gender Values:\n",data["Gender"].unique())

print("\nSelected Features:\n")

#add only required features 

features = data[
    ["Age", "Annual Income (k$)", "Spending Score (1-100)"]
]
    
print(features.head())

scaler = StandardScaler()

#standardize the features

scaled_features = scaler.fit_transform(features)

print("\nStandardized Data")
print(scaled_features)

print("\nOriginal Means: ")
print(features.mean())

#axis=0 means top to down through each column

print("\nStandardized Mean:")
print(scaled_features.mean(axis=0))

print("\nStandardized Standard Deviation:")
print(scaled_features.std(axis=0))

#creage a pca object with 2 principal components
pca = PCA(n_components=2)

pca_features = pca.fit_transform(scaled_features)

print("\nPCA Data:")
print(pca_features)

print("\nPCA Shape")
print(pca_features.shape)

print("\nExplained Variance Ratio:")
print(pca.explained_variance_ratio_)

print("\nTotal Variance Retained:")
print(pca.explained_variance_ratio_.sum())

wcss = []

for k in range(1,11,1):
	model = KMeans(
	        n_clusters = k,
	        random_state = 42,
	        n_init = 10
	)
	
	model.fit(pca_features)
	
	wcss.append(model.inertia_)
	
	print("K =", k, "| WCSS =", model.inertia_)

kmeans = KMeans(
    n_clusters=4,
    random_state=42,
    n_init=10
)

labels = kmeans.fit_predict(pca_features)
data["Cluster"] = labels

print("\nCustomer Segment Profiles:")

print(
    data.groupby("Cluster")[
        ["Age", "Annual Income (k$)", "Spending Score (1-100)"]
    ].mean().round(2)
)


# Create two graphs in one figure

fig, axes = plt.subplots(1, 2, figsize=(14, 6))

# First graph: Elbow Method

axes[0].plot(range(1, 11), wcss, marker="o")

axes[0].set_title("Elbow Method")
axes[0].set_xlabel("Number of Clusters (K)")
axes[0].set_ylabel("WCSS")
axes[0].grid(True)


# Second graph: Customer Segmentation

scatter = axes[1].scatter(
    pca_features[:, 0],
    pca_features[:, 1],
    c=labels,
    cmap="viridis",
    s=50
)

axes[1].set_title("Customer Segmentation With K-Means")
axes[1].set_xlabel("Principal Component 1")
axes[1].set_ylabel("Principal Component 2")
axes[1].grid(True)

fig.colorbar(scatter, ax=axes[1], label="Customer Cluster")

print("\nNumber of Customers in Each Cluster:")

print(data["Cluster"].value_counts().sort_index())

data.to_csv("customer_segments.csv", index=False)

print("Clustered dataset saved successfully!")

# Adjust spacing and display
plt.tight_layout()
plt.show()