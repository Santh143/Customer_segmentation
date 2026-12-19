import pandas as pd
import matplotlib.pyplot as plt
df=pd.read_csv("customer_data.csv",sep="\\t")
print(df.head())
print(df.shape)
print(df.info())
print(df.describe())
print("........................................................................................................")
print(df.isnull().sum())
df["Gender"]=df["Gender"].fillna(df["Gender"].mode()[0])
df["Age"]=df["Age"].fillna(df["Age"].median())
df["Annual Income (k$)"]=df["Annual Income (k$)"].fillna(df["Annual Income (k$)"].median())
df["Spending Score (1-100)"]=df["Spending Score (1-100)"].fillna(df["Spending Score (1-100)"].median())
print(df.isnull().sum())
print("......................................................")
print(df.duplicated().sum())
print(df["CustomerID"].duplicated())
#age
plt.figure(figsize=(8,5))
plt.hist(df["Age"],bins=5)
plt.title("Customer Age Distribution")
plt.xlabel("Age")
plt.ylabel("no.of customers")
plt.show()
# annual income
plt.figure(figsize=(8,5))
plt.hist(df["Annual Income (k$)"],bins=5)
plt.title("Annual Income (k$) distribution")
plt.xlabel("Annual Income (k$)")
plt.ylabel("Number of customers")
plt.show()



# Spending Score Distribution
plt.figure(figsize=(8, 5))
plt.hist(df["Spending Score (1-100)"], bins=10)
plt.title("Spending Score Distribution")
plt.xlabel("Spending Score")
plt.ylabel("Number of Customers")
plt.show()

#annual income vs spending
# Annual Income vs Spending Score
plt.figure(figsize=(8, 5))
plt.scatter(df["Annual Income (k$)"], df["Spending Score (1-100)"])
plt.title("Annual Income vs Spending Score")
plt.xlabel("Annual Income (k$)")
plt.ylabel("Spending Score")
plt.show()

# Select Features for Clustering
X = df[["Annual Income (k$)", "Spending Score (1-100)"]]

# Scale the Data
from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Elbow Method
from sklearn.cluster import KMeans

wcss = []

for i in range(1, 11):
    model = KMeans(n_clusters=i, random_state=42, n_init=10)
    model.fit(X_scaled)
    wcss.append(model.inertia_)

plt.figure(figsize=(8, 5))
plt.plot(range(1, 11), wcss, marker="o")
plt.title("Elbow Method")
plt.xlabel("Number of Clusters")
plt.ylabel("WCSS")
plt.show()

# Apply K-Means Clustering
kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)

df["Cluster"] = kmeans.fit_predict(X_scaled)

print(df.head())
# Customer Segmentation Graph
plt.figure(figsize=(8, 5))

plt.scatter(
    df["Annual Income (k$)"],
    df["Spending Score (1-100)"],
    c=df["Cluster"],
    cmap="rainbow"
)

plt.title("Customer Segmentation")
plt.xlabel("Annual Income (k$)")
plt.ylabel("Spending Score (1-100)")
plt.show()

# Cluster Analysis

print("Customer Count in Each Cluster")
print(df["Cluster"].value_counts())

print("........................................")

print("Average Income and Spending Score")
print(df.groupby("Cluster")[["Annual Income (k$)", "Spending Score (1-100)"]].mean())

# Save Final Dataset

df.to_csv("customer_segments.csv", index=False)

print("Customer Segmentation Project Completed Successfully!")
print("Final dataset saved successfully.")

