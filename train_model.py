# ==========================================================
# CUSTOMER SEGMENTATION USING K-MEANS CLUSTERING
# Model Training Script
# ==========================================================

# Step 1: Import Libraries

import pandas as pd
import matplotlib.pyplot as plt
import joblib

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler


# ==========================================================
# Step 2: Load Dataset
# ==========================================================

df = pd.read_csv("customer_dataset.csv")

print("First 5 Records:")
print(df.head())

print("\nDataset Shape:", df.shape)


# ==========================================================
# Step 3: Select Features
# ==========================================================

features = [
    "Annual Income (k$)",
    "Spending Score (1-100)"
]

X = df[features]


# ==========================================================
# Step 4: Standardize the Data
# ==========================================================

scaler = StandardScaler()

X_scaled = scaler.fit_transform(X)


# ==========================================================
# Step 5: Elbow Method
# ==========================================================

wcss = []

for i in range(1, 11):

    model = KMeans(
        n_clusters=i,
        random_state=42,
        n_init=10
    )

    model.fit(X_scaled)

    wcss.append(model.inertia_)


# ==========================================================
# Step 6: Plot Elbow Graph
# ==========================================================

plt.figure(figsize=(8, 5))

plt.plot(
    range(1, 11),
    wcss,
    marker="o"
)

plt.title("Elbow Method")
plt.xlabel("Number of Clusters (K)")
plt.ylabel("WCSS")
plt.grid(True)

plt.savefig("elbow_plot.png", dpi=300, bbox_inches="tight")

plt.show()


# ==========================================================
# Step 7: Train K-Means Model
# ==========================================================

K = 5

kmeans = KMeans(
    n_clusters=K,
    random_state=42,
    n_init=10
)

clusters = kmeans.fit_predict(X_scaled)


# ==========================================================
# Step 8: Add Cluster Labels
# ==========================================================

df["Cluster"] = clusters


# ==========================================================
# Step 9: Calculate Cluster Centres
# ==========================================================

centers = scaler.inverse_transform(
    kmeans.cluster_centers_
)


print("\nCluster Centres")
print("-" * 40)

for i, center in enumerate(centers):

    print(f"\nCluster {i}")
    print(f"Annual Income : {center[0]:.2f} k$")
    print(f"Spending Score: {center[1]:.2f}")


# ==========================================================
# Step 10: Assign Meaningful Segment Names
# ==========================================================

# Sort clusters according to their actual income and
# spending characteristics.

cluster_info = []

for i, center in enumerate(centers):

    income = center[0]
    spending = center[1]

    cluster_info.append(
        {
            "cluster": i,
            "income": income,
            "spending": spending
        }
    )


# Sort by income
income_sorted = sorted(
    cluster_info,
    key=lambda x: x["income"]
)


# Lowest income clusters
lowest_income = income_sorted[:2]

# Highest income clusters
highest_income = income_sorted[-2:]


# Remaining cluster
middle_income = [
    x for x in cluster_info
    if x["cluster"] not in
    [c["cluster"] for c in lowest_income + highest_income]
]


segment_names = {}


# ----------------------------------------------------------
# Low Income Clusters
# ----------------------------------------------------------

if len(lowest_income) == 2:

    low_1, low_2 = lowest_income

    if low_1["spending"] < low_2["spending"]:

        segment_names[low_1["cluster"]] = "Low Income - Low Spending"
        segment_names[low_2["cluster"]] = "Low Income - High Spending"

    else:

        segment_names[low_2["cluster"]] = "Low Income - Low Spending"
        segment_names[low_1["cluster"]] = "Low Income - High Spending"


# ----------------------------------------------------------
# High Income Clusters
# ----------------------------------------------------------

if len(highest_income) == 2:

    high_1, high_2 = highest_income

    if high_1["spending"] < high_2["spending"]:

        segment_names[high_1["cluster"]] = "High Income - Low Spending"
        segment_names[high_2["cluster"]] = "High Income - High Spending"

    else:

        segment_names[high_2["cluster"]] = "High Income - Low Spending"
        segment_names[high_1["cluster"]] = "High Income - High Spending"


# ----------------------------------------------------------
# Middle Income Cluster
# ----------------------------------------------------------

if len(middle_income) == 1:

    segment_names[
        middle_income[0]["cluster"]
    ] = "Average Income - Average Spending"


# ==========================================================
# Step 11: Add Segment Names to Dataset
# ==========================================================

df["Segment"] = df["Cluster"].map(segment_names)


# ==========================================================
# Step 12: Display Segment Information
# ==========================================================

print("\nCustomer Segments")
print("-" * 60)

for cluster in sorted(segment_names):

    center = centers[cluster]

    print(f"\nCluster {cluster}")
    print(f"Segment       : {segment_names[cluster]}")
    print(f"Annual Income : {center[0]:.2f} k$")
    print(f"Spending Score: {center[1]:.2f}")


# ==========================================================
# Step 13: Display Customer Distribution
# ==========================================================

print("\nCustomer Distribution")
print("-" * 40)

print(
    df["Segment"].value_counts()
)


# ==========================================================
# Step 14: Scatter Plot
# ==========================================================

plt.figure(figsize=(10, 6))

plt.scatter(
    df["Annual Income (k$)"],
    df["Spending Score (1-100)"],
    c=df["Cluster"],
    cmap="rainbow",
    s=80
)

plt.xlabel("Annual Income (k$)")
plt.ylabel("Spending Score (1-100)")
plt.title("Customer Segmentation using K-Means")

plt.savefig(
    "customer_segments.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()


# ==========================================================
# Step 15: Scatter Plot with Centroids
# ==========================================================

plt.figure(figsize=(10, 6))

plt.scatter(
    df["Annual Income (k$)"],
    df["Spending Score (1-100)"],
    c=df["Cluster"],
    cmap="rainbow",
    s=80,
    label="Customers"
)

plt.scatter(
    centers[:, 0],
    centers[:, 1],
    c="black",
    marker="X",
    s=250,
    label="Centroids"
)

plt.xlabel("Annual Income (k$)")
plt.ylabel("Spending Score (1-100)")
plt.title("Customer Segmentation with Centroids")

plt.legend()

plt.savefig(
    "customer_segments_centroids.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()


# ==========================================================
# Step 16: Save Trained Model
# ==========================================================

joblib.dump(
    kmeans,
    "kmeans_model.pkl"
)


# ==========================================================
# Step 17: Save Scaler
# ==========================================================

joblib.dump(
    scaler,
    "scaler.pkl"
)


# ==========================================================
# Step 18: Save Segment Mapping
# ==========================================================

joblib.dump(
    segment_names,
    "segment_names.pkl"
)


# ==========================================================
# Step 19: Save Final Dataset
# ==========================================================

df.to_csv(
    "customer_dataset_with_clusters.csv",
    index=False
)


# ==========================================================
# Step 20: Final Message
# ==========================================================

print("\n" + "=" * 60)
print("MODEL TRAINING COMPLETED SUCCESSFULLY")
print("=" * 60)

print("\nFiles Generated:")
print("1. kmeans_model.pkl")
print("2. scaler.pkl")
print("3. segment_names.pkl")
print("4. customer_dataset_with_clusters.csv")
print("5. elbow_plot.png")
print("6. customer_segments.png")
print("7. customer_segments_centroids.png")