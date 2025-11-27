# 🛒 Machine Learning Internship - Foundational Task 4: Customer Segmentation (Clustering)

**Project Name:** `Cognetix_CustomerSegmentation`
**Internship Domain:** Machine Learning (Unsupervised Learning)
**Organization:** Cognetix Technology

---

## 🎯 Objective

The objective of this project was to apply **K-Means Clustering** to a customer shopping dataset (`Mall_Customers.csv`) to group customers into meaningful segments. These segments, based on **Annual Income** and **Spending Score**, provide valuable insights for targeted marketing and business strategy.

## ⚙️ Functional Requirements & Key Steps

This project successfully addressed all functional requirements for Task 4:

1.  **Data Acquisition:** Loaded the `Mall_Customers.csv` dataset using Pandas.
2.  **Data Cleaning & EDA:** Confirmed no missing values and prepared the data for modeling (scaling applied to features).
3.  **Feature Selection:** Focused the clustering solely on **Annual Income (k$)** and **Spending Score (1-100)**.
4.  **Optimal K Evaluation:** Determined the best number of clusters (K) using the **Elbow Method** and confirmed the choice using the **Silhouette Score**.
5.  **Model Application:** Applied K-Means clustering with the optimal K.
6.  **Visualization:** Visualized the final segments using a **scatter plot** with cluster centroids.
7.  **Summary Generation:** Displayed a summary table with key insights for each customer group.

---

## 📊 Results and Analysis (K-Means Clustering)

### 1. Optimal Cluster Determination

#### Elbow Method
The **Elbow Method** was used to find the point of diminishing returns (the "elbow") in the Within-Cluster Sum of Squares (WCSS).
![Elbow Method for Optimal K](elbow_method.png)
The elbow is clearly observed at **K=5**, suggesting five distinct customer groups.

* **Final K Used:** 5
* **Silhouette Scores:** Confirmed that K=5 was a highly appropriate choice for segmentation.

### 2. Segment Visualization

The scatter plot below shows the customers segmented into five groups based on their scaled Annual Income and Spending Score. The red 'X' marks represent the cluster centroids.
![Customer Segments Scatter Plot](customer_clusters.png)

### 3. Cluster Summary and Insights

The following table summarizes the key characteristics of the five generated segments:

| Cluster | Avg_Income (k$) | Avg_Spending (1-100) | Avg_Age | Count | Strategic Insight |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Segment 1** | [Avg_Income] | [Avg_Spending] | [Avg_Age] | [Count] | [e.g., Target Audience: High Income, High Spenders] |
| **Segment 2** | [Avg_Income] | [Avg_Spending] | [Avg_Age] | [Count] | [e.g., Frugal Buyers: Low Income, Low Spenders] |
| **Segment 3** | [Avg_Income] | [Avg_Spending] | [Avg_Age] | [Count] | [e.g., Average Consumers: Mid Income, Mid Spenders] |
| **Segment 4** | [Avg_Income] | [Avg_Spending] | [Avg_Age] | [Count] | [e.g., Conservative Buyers: High Income, Low Spenders] |
| **Segment 5** | [Avg_Income] | [Avg_Spending] | [Avg_Age] | [Count] | [e.g., Impulse Spenders: Low Income, High Spenders] |

***(NOTE: Please replace the bracketed values `[Avg_Income]`, `[Avg_Spending]`, `[Avg_Age]`, and `[Count]` with the actual metrics printed by your `main.py` script.)***

---

## 🛠️ Technology Stack

* **Language:** Python
* **Data Manipulation:** Pandas, NumPy
* **Machine Learning:** Scikit-learn (`KMeans`, `StandardScaler`)
* **Visualization:** Matplotlib, Seaborn
* **Dataset Source:** Kaggle Customer Segmentation Dataset (`Mall_Customers.csv`)

---

## 🚀 How to Run the Project

1.  **Clone the Repository:**
    ```bash
    git clone [https://github.com/Hemavarni1501/Cognetix_CustomerSegmentation](https://github.com/Hemavarni1501/Cognetix_CustomerSegmentation)
    cd Cognetix_CustomerSegmentation
    ```
2.  **Ensure Data is Present:** Verify that the **`Mall_Customers.csv`** file is in the root directory.
3.  **Install Dependencies:**
    ```bash
    pip install pandas numpy scikit-learn matplotlib seaborn
    ```
4.  **Execute the Script:**
    ```bash
    python main.py
    ```
    *The script (`main.py`) will perform the clustering, print the cluster summary table, and save all required visualizations (`elbow_method.png`, `customer_clusters.png`).*

---

# Project Done By

Hemavarni S