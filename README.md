## 1. Project Overview

The Customer Segmentation Project aims to divide customers into different groups based on their annual income and spending score using Machine Learning.

This project uses the K-Means Clustering algorithm to identify customer groups and understand their spending behaviour.

## 2. Project Objective

- Analyze customer demographics and spending behaviour.
- Identify different customer groups.
- Understand the relationship between annual income and spending score.
- Apply K-Means clustering to segment customers.
- Visualize customer segments using graphs.

## 3. Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Scikit-learn
- Visual Studio Code

## 4. Dataset Information

The dataset contains 1000 customer records with the following columns:

| Column | Description |
|---|---|
| CustomerID | Unique customer ID |
| Gender | Customer gender |
| Age | Customer age |
| Annual Income (k$) | Annual income |
| Spending Score (1-100) | Customer spending score |

## 5. Data Cleaning

The following data cleaning operations were performed:

- Checked missing values.
- Filled missing Gender values using Mode.
- Filled missing numerical values using Median.
- Checked duplicate records.
- Verified the dataset after cleaning.

## 6. Exploratory Data Analysis (EDA)

The following visualizations were created:

- Customer Age Distribution
- Annual Income Distribution
- Spending Score Distribution
- Annual Income vs Spending Score

These graphs help understand customer characteristics and spending patterns.

## 7. Machine Learning Algorithm

**K-Means Clustering**

K-Means is an unsupervised machine learning algorithm used to divide data into different groups based on similarities.

Steps performed:

1. Selected Annual Income and Spending Score features.
2. Scaled the data using StandardScaler.
3. Used the Elbow Method to select the number of clusters.
4. Applied K-Means clustering with 3 clusters.
5. Assigned cluster labels to customers.
6. Visualized the customer segments.

## 8. Customer Segmentation

The customers were divided into three groups:

- Cluster 0
- Cluster 1
- Cluster 2

Each cluster represents customers with similar income and spending score patterns.

## 9. Project Output

The project generates a new CSV file named:

`customer_segments.csv`

This file contains the original customer information along with the assigned cluster number.

## 10. How to Run the Project

**Step 1:** Install the required libraries.

```bash
pip install pandas numpy matplotlib scikit-learn
```

**Step 2:** Open the project folder in Visual Studio Code.

**Step 3:** Run the Python file.

```bash
python main.py
```

**Step 4:** View the generated graphs and customer segmentation results.

## 11. Conclusion

This project demonstrates how machine learning can be used to segment customers based on annual income and spending score.

By using K-Means clustering, customers can be divided into different groups. This analysis helps understand customer behaviour and can support businesses in making better marketing decisions.

## 12. Future Enhancement

- Build an interactive dashboard using Power BI or Streamlit.
- Include more customer behaviour data.
- Improve customer segmentation using additional features.