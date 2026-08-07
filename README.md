# 🧑‍💼 Smart Customer Segmentation using K-Means Clustering

## 📌 Project Overview

This project focuses on **Smart Customer Segmentation using K-Means Clustering**, an unsupervised machine learning technique used to divide customers into distinct groups based on their **Annual Income** and **Spending Score**.

The goal of this project is to identify customers with similar purchasing behavior and spending patterns. These customer segments can help businesses understand their customers better and make data-driven decisions for marketing, promotions, and customer relationship management.

---

## ⚙️ How the Program Works

The program loads customer data from a CSV file and performs data preprocessing before applying the **K-Means Clustering algorithm**. The relevant numerical features, such as Annual Income and Spending Score, are standardized using `StandardScaler` to ensure that both features contribute appropriately to the clustering process. The **Elbow Method** is then used to determine a suitable number of clusters by analyzing the Within-Cluster Sum of Squares (WCSS). After selecting the optimal number of clusters, K-Means is applied to group customers based on their similarities. Finally, the resulting customer segments are visualized using a scatter plot, allowing the different customer groups to be easily interpreted.

---

## 🛠️ Technologies Used

* **Python**
* **Pandas** – Data loading and manipulation
* **NumPy** – Numerical operations
* **Scikit-learn** – Machine learning and preprocessing
* **Matplotlib** – Data visualization
* **Streamlit** – Web application interface
* **K-Means Clustering** – Customer segmentation algorithm
* **StandardScaler** – Feature scaling

---

## 🔍 Features

* 📂 Upload and process customer datasets
* 📊 Display customer data and dataset information
* 🧹 Data preprocessing and feature selection
* 📏 Feature scaling using StandardScaler
* 📈 Elbow Method for selecting the optimal number of clusters
* 🤖 K-Means clustering for customer segmentation
* 📊 Interactive visualization of customer segments
* 👥 Identification of customers with similar spending behavior
* 🌐 User-friendly Streamlit web interface

---

## 📁 Project Structure

```text
Web-Customer-Segmentation-KMeans/
│
├── app.py
├── train_model.py
├── customer_dataset.csv
│
├── kmeans_model.pkl
├── scaler.pkl
├── segment_names.pkl
│
├── elbow_plot.png
├── customer_segments.png
├── customer_segments_centroids.png
│
├── requirements.txt
├── README.md
└── .gitignore
```

---

## 📊 Dataset

The project uses customer-related data containing information such as:

* **Customer ID**
* **Gender**
* **Age**
* **Annual Income**
* **Spending Score**

For clustering, the primary features used are:

* **Annual Income**
* **Spending Score**

These features help identify groups of customers based on their income and purchasing behavior.

---

## 🧠 Machine Learning Algorithm

### K-Means Clustering

**K-Means** is an unsupervised machine learning algorithm that divides data points into a predefined number of clusters.

The algorithm works by:

1. Selecting the number of clusters `K`.
2. Initializing cluster centroids.
3. Assigning each data point to the nearest centroid.
4. Calculating new centroid positions.
5. Reassigning data points based on the updated centroids.
6. Repeating the process until the centroids stabilize.

The objective is to minimize the distance between data points and their assigned cluster centroids.

---

## 📐 Elbow Method

The **Elbow Method** is used to determine an appropriate value of `K`.

The algorithm is run with different numbers of clusters, and the **WCSS (Within-Cluster Sum of Squares)** is calculated for each value.

The value of `K` where the decrease in WCSS begins to slow significantly forms an **"elbow"** in the graph and is considered a suitable number of clusters.

---

## 📈 Customer Segments

After applying K-Means clustering, customers can generally be divided into groups such as:

| Segment                 | Customer Characteristics      |
| ----------------------- | ----------------------------- |
| 💎 High Value           | High income and high spending |
| 💰 Careful Spenders     | High income but low spending  |
| 🛍️ Potential Customers | Low income but high spending  |
| 👤 Low Engagement       | Low income and low spending   |

The exact cluster characteristics depend on the dataset and the resulting cluster centroids.

---

## 🌐 Streamlit Web Application

The project includes a **modern Streamlit-based web interface** that makes the customer segmentation process easier to use and more visually engaging.

The application allows users to:

* View the dataset
* Explore customer information
* Select clustering parameters
* Analyze the Elbow Method
* Apply K-Means clustering
* Visualize customer segments
* Understand the characteristics of different customer groups

---

## ▶️ How to Run the Project

### 1. Clone the Repository

```bash
git clone https://github.com/KhanSufiyan/Web-Customer-Segmentation-KMeans.git
```

### 2. Navigate to the Project Folder

```bash
cd Web-Customer-Segmentation-KMeans
```

### 3. Install Required Libraries

```bash
pip install -r requirements.txt
```

### 4. Run the Streamlit Application

```bash
streamlit run app.py
```

The application will open in your browser.

---

## 📦 Requirements

The main libraries required for this project are:

```text
pandas
numpy
scikit-learn
matplotlib
streamlit
```

---

## 🎯 Project Objectives

* Understand the concept of **unsupervised learning**
* Apply K-Means clustering to real-world customer data
* Identify meaningful customer segments
* Learn how to select the number of clusters using the Elbow Method
* Understand the importance of feature scaling
* Visualize clustering results
* Build a machine learning web application using Streamlit

---

## 💡 Applications

Customer segmentation can be useful in:

* 🎯 Targeted marketing
* 📢 Personalized advertising
* 🛍️ Product recommendations
* 💰 Customer value analysis
* 🎁 Promotional campaigns
* 🤝 Customer relationship management
* 📊 Business strategy and decision-making

---

## 📚 What I Learned

This project helped me understand:

* Unsupervised Machine Learning
* K-Means Clustering
* Centroids and cluster assignment
* Feature scaling using StandardScaler
* Elbow Method and WCSS
* Customer behavior analysis
* Data visualization using Matplotlib
* Building ML applications with Streamlit
* Interpreting clustering results

---

## 🚀 Future Improvements

Possible improvements include:

* Adding more customer features for clustering
* Implementing **PCA** for dimensionality reduction
* Comparing K-Means with other clustering algorithms
* Adding interactive Plotly visualizations
* Providing detailed profiles for each customer segment
* Adding downloadable segmented customer data
* Deploying the Streamlit application online

---

## 👨‍💻 Author

**Khan Sufiyan**

Machine Learning & Python Project

---

## ⭐ Support

If you found this project useful, consider giving the repository a ⭐ on GitHub.
