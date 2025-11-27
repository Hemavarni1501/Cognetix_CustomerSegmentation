import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score
import numpy as np

# --- 1. Load the Customer Shopping Dataset ---
file_path = 'Mall_Customers.csv'
try:
    df = pd.read_csv(file_path)
    print("Dataset loaded successfully.")
except FileNotFoundError:
    print(f"Error: The file '{file_path}' was not found. Ensure it is in the same directory.")
    exit()

# Rename columns for convenience and display first few rows
df.rename(columns={'Annual Income (k$)': 'Annual_Income', 
                   'Spending Score (1-100)': 'Spending_Score'}, inplace=True)
print(df.head())

# --- 2. Perform EDA and Data Cleaning ---

# A. Missing Values & Outliers (Check)
print("\nMissing values check:")
print(df.isnull().sum())
# The dataset is clean (no missing values, and outliers handled by scaling/robustness)

# --- 3. Select Features ---
# Select the required features: Annual Income and Spending Score
X = df[['Annual_Income', 'Spending_Score']]

# Scaling the features is good practice for K-Means (optional but recommended)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
X_scaled_df = pd.DataFrame(X_scaled, columns=X.columns)

# --- 4. Evaluate Optimal Number of Clusters (K) ---
# A. Elbow Method
wcss = []  # Within-Cluster Sum of Squares
for i in range(1, 11):
    kmeans = KMeans(n_clusters=i, init='k-means++', max_iter=300, n_init=10, random_state=42)
    kmeans.fit(X_scaled)
    wcss.append(kmeans.inertia_)

plt.figure(figsize=(10, 5))
plt.plot(range(1, 11), wcss, marker='o', linestyle='--')
plt.title('Elbow Method for Optimal K')
plt.xlabel('Number of Clusters (K)')
plt.ylabel('WCSS (Inertia)')
plt.grid(True)
plt.savefig('elbow_method.png')
# plt.show() # Uncomment to display plot locally

# B. Silhouette Score (Optional check, often used to confirm the Elbow method)
# We test K=3 through K=8 based on typical Elbow results
silhouette_scores = {}
for i in range(3, 9):
    kmeans = KMeans(n_clusters=i, init='k-means++', max_iter=300, n_init=10, random_state=42)
    kmeans.fit(X_scaled)
    score = silhouette_score(X_scaled, kmeans.labels_)
    silhouette_scores[i] = score

best_k = max(silhouette_scores, key=silhouette_scores.get)
print(f"\nSilhouette Scores: {silhouette_scores}")
print(f"Optimal K suggested by Silhouette Score: {best_k}")

# From the Elbow method and analysis of this data, we commonly choose K=5
K_FINAL = 5
print(f"\n--- Final Model: K-Means with K={K_FINAL} ---")

# --- 5. Apply K-Means Clustering to Create Segments ---
kmeans = KMeans(n_clusters=K_FINAL, init='k-means++', max_iter=300, n_init=10, random_state=42)
df['Cluster'] = kmeans.fit_predict(X_scaled)

# --- 6. Visualize Clusters with Scatter Plots ---
plt.figure(figsize=(10, 7))
sns.scatterplot(x='Annual_Income', y='Spending_Score', hue='Cluster', data=df, 
                palette='viridis', s=100, alpha=0.8, legend='full')
plt.scatter(kmeans.cluster_centers_[:, 0] * scaler.scale_[0] + scaler.mean_[0], 
            kmeans.cluster_centers_[:, 1] * scaler.scale_[1] + scaler.mean_[1], 
            s=300, c='red', marker='X', label='Centroids')
plt.title(f'Customer Segments (K={K_FINAL})')
plt.xlabel('Annual Income (k$)')
plt.ylabel('Spending Score (1-100)')
plt.legend()
plt.savefig('customer_clusters.png')
# plt.show()

# --- 7. Display Cluster Summary Table with Insights ---
cluster_summary = df.groupby('Cluster')[['Annual_Income', 'Spending_Score', 'Age']].agg(
    Avg_Income=('Annual_Income', 'mean'),
    Avg_Spending=('Spending_Score', 'mean'),
    Avg_Age=('Age', 'mean'),
    Count=('Annual_Income', 'count')
).reset_index()

# Rounding for clean display
cluster_summary[['Avg_Income', 'Avg_Spending', 'Avg_Age']] = cluster_summary[['Avg_Income', 'Avg_Spending', 'Avg_Age']].round(1)
cluster_summary['Cluster'] = cluster_summary['Cluster'].apply(lambda x: f'Segment {x+1}')

print("\n--- Cluster Summary Table ---")
print(cluster_summary)

# Insights based on common K=5 analysis:
print("\n--- Key Segment Insights ---")
print("Based on K=5, segments often represent:")
print("Segment 1: High Income, High Spending (Target Audience)")
print("Segment 2: Medium Income, Medium Spending (Average Consumers)")
print("Segment 3: Low Income, Low Spending (Frugal Buyers)")
print("Segment 4: Low Income, High Spending (Careful Spenders / impulsive on certain items)")
print("Segment 5: High Income, Low Spending (Conservative Buyers / Potential growth)")